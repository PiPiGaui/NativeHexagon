// Opt-in in-process adapter. Reuse the daemon backend, without registering it.
#define main native_ane_daemon_entry
#include "../package/NativeANE/baldur_aned.mm"
#undef main
#include <memory>

namespace {
struct Chain {
    baldur::B plan;
    size_t nx,ny;
    bool dense;
    U required=BH_FEATURE_SPARSE;
};
unsigned clients=0;
dispatch_source_t idleTimer;
void armIdleTimer() {
    if (idleTimer) return;
    idleTimer=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,
                                     dispatch_get_global_queue(QOS_CLASS_UTILITY,0));
    dispatch_source_set_event_handler(idleTimer,^{
        std::lock_guard<std::mutex> lock(gState.mu);
        auto &h=gState.htp;
        if (clients && h.live && h.nowSec()-h.lastUseSec>=0.5) h.releaseSession();
    });
    dispatch_source_set_timer(idleTimer,dispatch_time(DISPATCH_TIME_NOW,500*NSEC_PER_MSEC),
                              250*NSEC_PER_MSEC,25*NSEC_PER_MSEC);
    dispatch_resume(idleTimer);
}
}

void *localChainCreate(NSData *mil,NSData *weights,size_t nx,size_t ny) {
    if (!mil.length || !weights.length) return nullptr;
    const auto *w=static_cast<const uint8_t *>(weights.bytes);
    std::string_view text((const char *)mil.bytes,mil.length);
    std::vector<baldur::Mil> functions;
    std::string error;
    baldur::B data(w,w+weights.length);
    baldur::BaldurHtpGraph graph;
    baldur::Report issues;
    if (!baldur::parseMilProgram(text,data,functions,error) || functions.size()!=1 ||
        !baldur::baldur_mil_lower(functions.front(),makeBaldurHtpCaps(),graph,issues)) return nullptr;
    auto model=std::make_unique<Chain>();
    model->dense=!packSparsePlan(graph,model->plan);
    if (model->dense && !baldur::lowerDensePlan(graph,model->plan,true,true)) return nullptr;
    BhSparse h;
    memcpy(&h,model->plan.data(),sizeof(h));
    if (model->dense) {
        baldur::DenseIO io;
        memcpy(&io,model->plan.data(),sizeof(io));
        U k=h.k,total=0;
        for (U i=0;i<h.layers;++i) { total+=k*h.n[i]; k=h.n[i]; }
        model->required=total>BH_DENSE_WORDS?BH_FEATURE_STREAM:BH_FEATURE_WIDE;
        if(nx!=io.inBytes() || ny!=io.outBytes()) return nullptr;
    } else if (nx!=BH_LINE*h.k || ny!=BH_LINE*h.n[h.layers-1]) return nullptr;
    model->nx=nx;
    model->ny=ny;
    std::lock_guard<std::mutex> lock(gState.mu);
    auto &backend=gState.htp;
    if (!backend.ensureLive() ||
        !(backend.features&model->required)) {
        if (!clients) backend.releaseSession();
        return nullptr;
    }
    armIdleTimer();
    ++clients;
    return model.release();
}

bool localChainPredict(void *opaque,const void *src,void *dst) {
    std::lock_guard<std::mutex> lock(gState.mu);
    auto &model=*static_cast<Chain *>(opaque);
    auto &h=gState.htp;
    if (!h.ensureLive() || !(h.features&model.required)) return false;
    auto begin=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    auto result=h.runLinear(model.dense,model.plan,src,model.nx,model.ny);
    h.sparseNs+=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-begin;
    if (!result) return false;
    memcpy(dst,result,model.ny);
    return true;
}

void localChainRelease(void *opaque) {
    std::lock_guard<std::mutex> lock(gState.mu);
    gState.htp.clearResident();
    delete static_cast<Chain *>(opaque);
    if (!--clients) {
        dispatch_source_cancel(idleTimer);
        idleTimer=nil;
        gState.htp.releaseSession();
    }
}
