// SPDX-License-Identifier: BSD-2-Clause-Patent
// Paired end-to-end CoreML prediction timings. Each backend receives the
// same input, warm-up count, sample count and output validation per round.
#import <CoreML/CoreML.h>
#import "BaldurANESession.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>
#include <vector>
#include <unistd.h>
#include <fstream>

static MLModel *openModel(NSURL *url, MLComputeUnits units, NSError **error) {
    MLModelConfiguration *config=[MLModelConfiguration new];
    config.computeUnits=units;
    if (getenv("ANE_FAST_PREDICTION")) {
        if (@available(macOS 15.0,*)) {
            MLOptimizationHints *hints=[MLOptimizationHints new];
            hints.specializationStrategy=MLSpecializationStrategyFastPrediction;
            config.optimizationHints=hints;
        }
    }
    return [MLModel modelWithContentsOfURL:url configuration:config error:error];
}

static bool readOutput(id<MLFeatureProvider> provider, bool head, std::vector<float> &out, NSInteger expected=8192) {
    for (int j=1; j<=(head ? 8 : 1); ++j) {
        NSString *key=head ? [NSString stringWithFormat:@"logits%d",j] : (provider.featureNames.count == 1 ? provider.featureNames.anyObject : nil);
        if (!key) return false;
        MLMultiArray *a=[provider featureValueForName:key].multiArrayValue;
        if (!a || a.count!=(head ? 16032 : expected)) return false;
        for (NSInteger i=0; i<a.count; ++i) {
            float f=a[i].floatValue;
            if (!std::isfinite(f)) return false;
            out.push_back(f);
        }
    }
    return true;
}

// Reuse caller-owned IOSurfaces through the public synchronous prediction API.
static MLMultiArray *surfaceArray(NSArray<NSNumber *> *dims) {
    if (dims.count!=2 || dims[1].integerValue%32) return nil;
    CVPixelBufferRef pixel=nullptr;
    NSDictionary *attrs=@{(__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey:@{}};
    if (CVPixelBufferCreate(kCFAllocatorDefault,dims[1].integerValue,dims[0].integerValue,
        kCVPixelFormatType_OneComponent16Half,(__bridge CFDictionaryRef)attrs,&pixel)) return nil;
    MLMultiArray *a=[[MLMultiArray alloc] initWithPixelBuffer:pixel shape:dims];
    CVPixelBufferRelease(pixel);
    return a;
}

int main(int argc, char **argv) {
    const bool automatic=argc==6 && !strcmp(argv[5],"default");
    if (argc<3 || (argc>5 && !automatic) || (automatic && !strcmp(argv[1],"session")) ||
        (strcmp(argv[1],"head") && strcmp(argv[1],"mlp") && strcmp(argv[1],"session"))) {
        fprintf(stderr,"usage: baldur-ane-compare head|mlp|session MODEL.mlmodelc [rounds] [fixed|scale|vary] [default]\n");
        return 1;
    }
    @autoreleasepool {
        const bool head=!strcmp(argv[1],"head"), session=!strcmp(argv[1],"session");
        const int rounds=argc>3 ? atoi(argv[3]) : 12, samples=head ? 21 : (getenv("ANE_SHORT_BENCH") ? 11 : 101);
        const char *pattern=argc>4 ? argv[4] : "vary";
        if (rounds<=0 || (strcmp(pattern,"fixed") && strcmp(pattern,"scale") && strcmp(pattern,"vary"))) return 1;
        NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
        NSError *error=nil;
        id models[2];
        models[0]=openModel(url,MLComputeUnitsCPUOnly,&error);
        if (session) models[1]=[BaldurANESession sessionWithModelURL:url error:&error];
        // Leave device selection entirely to CoreML. Confirm the actual
        // backend separately using the device's evaluation counters.
        else if (automatic) models[1]=[MLModel modelWithContentsOfURL:url error:&error];
        else models[1]=openModel(url,MLComputeUnitsCPUAndNeuralEngine,&error);
        if (!models[0] || !models[1]) { NSLog(@"load failed %@",error); return 2; }
        MLModelDescription *desc=[(MLModel *)models[0] modelDescription];
        NSArray *shape=desc.inputDescriptionsByName[@"x"].multiArrayConstraint.shape;
        NSInteger expected=1;
        if (!head) {
            if (shape.count!=2 || desc.outputDescriptionsByName.count!=1) return 2;
            for (NSNumber *d in desc.outputDescriptionsByName.allValues.firstObject.multiArrayConstraint.shape) {
                if (d.integerValue<=0 || d.integerValue>INT_MAX/expected) return 2;
                expected*=d.integerValue;
            }
        }
        const bool reuse=!head && !session && getenv("ANE_REUSE_IO");
        MLPredictionOptions *options=nil;
        MLMultiArray *backing=nil;
        NSString *outputKey=desc.outputDescriptionsByName.allKeys.firstObject;
        if (reuse) {
            backing=surfaceArray(desc.outputDescriptionsByName[outputKey].multiArrayConstraint.shape);
            if (!backing) return 2;
            options=[MLPredictionOptions new];
            options.outputBackings=@{outputKey:backing};
        }
        MLMultiArray *x=reuse?surfaceArray(shape):[[MLMultiArray alloc] initWithShape:head ? @[@1,@1,@3072] : shape
                                                 dataType:MLMultiArrayDataTypeFloat16 error:&error];
        if (!x || (!head && (x.strides[1].intValue!=1 || x.strides[0].intValue!=x.shape[1].intValue))) return 2;
        auto *input=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{head ? @"hidden_states" : @"x":x}
                                                                      error:&error];
        if (!input) return 2;
#ifdef NATIVE_ANE_LOCAL_HTP
        const char *sessionLabel="local-HTP";
        const char *other=getenv("ANE_TEST_SWITCH");
        id alternate=nil;
        MLModel *alternateCPU=nil;
        if (session && other) {
            NSURL *second=[NSURL fileURLWithPath:[NSString stringWithUTF8String:other]];
            alternateCPU=openModel(second,MLComputeUnitsCPUOnly,&error);
            alternate=[BaldurANESession sessionWithModelURL:second error:&error];
            if (!alternate || !alternateCPU) return 6;
        }
#else
        const char *sessionLabel="session";
#endif
        const char *digits=getenv("ANE_DIGITS");
        std::ifstream pixels,labels;
        int hits[2]={},seen=0;
        bool tokens=digits && !strcmp(digits,"block");
        if (digits) {
            if (head || x.count!=2048 || expected!=2048 || (!tokens && strcmp(digits,"vision"))) return 9;
            pixels.open(std::string(digits)+".in",std::ios::binary);
            labels.open(std::string(digits)+".labels",std::ios::binary);
        }
        const char *reference=getenv("ANE_COMPARE_REFERENCE");
        std::ifstream oracle;
        if (reference) {
            if (head || strcmp(pattern,"vary")) return 9;
            oracle.open(reference,std::ios::binary);
            if (!oracle) return 9;
        }
        int wins=0;
        bool mismatch=false;
        for (int r=0; r<rounds; ++r) @autoreleasepool {
            const float scale=!strcmp(pattern,"fixed") ? 1.f : 1.f-0.0625f*(r%6);
#ifdef NATIVE_ANE_LOCAL_HTP
            if (r && getenv("ANE_TEST_IDLE")) usleep(1000000);
#endif
            const int shift=!strcmp(pattern,"vary") ? r*5 : 0;
            auto *data=(__fp16 *)x.dataPointer;
            for (int i=0; i<x.count; ++i) {
                data[i]=head ? ((i+shift)%17-8)*.05f : ((i*7+shift)%73-36)*.03125f;
                data[i]*=scale;
            }
            if (digits && !pixels.read((char *)data,4096)) return 9;
#ifdef NATIVE_ANE_LOCAL_HTP
            if (alternate) {
                std::vector<float> ref,got;
                if (!readOutput([alternateCPU predictionFromFeatures:input error:&error],false,ref) ||
                    !readOutput([alternate predictionFromFeatures:input error:&error],false,got)) return 7;
                for (size_t i=0;i<ref.size();i++)
                    if (fabsf(ref[i]-got[i])>0.002f) return 8;
                printf("PASS alternate round=%d count=%zu\n",r,got.size());
            }
#endif
            double med[2];
            std::vector<float> y[2];
            for (int pass=0; pass<2; ++pass) {
                int j=(r%2)^pass;
                std::vector<double> t;
                for (int k=-3; k<samples; ++k) @autoreleasepool {
                    uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                    id<MLFeatureProvider> out=(reuse && j) ?
                        [(MLModel *)models[j] predictionFromFeatures:input options:options error:&error] :
                        [models[j] predictionFromFeatures:input error:&error];
                    double elapsed=(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start)/1e6;
                    if (!out || error) { NSLog(@"prediction failed %@",error); return 3; }
                    if (reuse && j && k==samples-1)
                        printf("output_reused=%d\n",[out featureValueForName:outputKey].multiArrayValue==backing);
                    if (k>=0) t.push_back(elapsed);
                    if (k==samples-1 && !readOutput(out,head,y[j],expected)) return 4;
                }
                std::sort(t.begin(),t.end());
                med[j]=t[samples/2];
                auto peak=std::max_element(y[j].begin(),y[j].end());
                printf("round=%d %s n=%d min=%.5f p50=%.5f p90=%.5f argmax=%td v=%.6f y0=%.6f\n",
                       r,j ? (session ? sessionLabel : automatic ? "default" : "CPU+ANE") : "CPU",samples,t.front(),med[j],
                       t[samples*9/10],peak-y[j].begin(),*peak,y[j].front());
            }
            if (digits) {
                for (int b=0;b<(tokens?1:32);++b) {
                    int target=labels.get();
                    if (target<0 || target>=10) return 9;
                    ++seen;
                    for (int j=0;j<2;++j) {
                        float scores[10]={};
                        for (int i=0;i<(tokens?32:1);++i)
                            for (int c=0;c<10;++c) scores[c]+=y[j][64*(b+i)+c];
                        hits[j]+=std::max_element(scores,scores+10)-scores==target;
                    }
                }
            }
            float maxDiff=0;
            double sum=0;
            for (size_t i=0; i<y[0].size(); ++i) {
                float d=std::abs(y[0][i]-y[1][i]);
                maxDiff=std::max(maxDiff,d);
                sum+=d*d;
            }
            printf("pair=%d CPU=%.5f %s=%.5f speed=%.3f count=%zu err=%.8f rms=%.8f\n",
                   r,med[0],session ? sessionLabel : automatic ? "default" : "CPU+ANE",med[1],med[0]/med[1],
                   y[0].size(),maxDiff,std::sqrt(sum/y[0].size()));
            fflush(stdout);
            if (reference) {
                std::vector<float> ref(y[0].size());
                if (!oracle.read((char *)ref.data(),ref.size()*sizeof(float))) return 9;
                float cpu=0,device=0;
                for (size_t i=0;i<ref.size();++i) {
                    if (!std::isfinite(ref[i])) return 9;
                    cpu=std::max(cpu,std::abs(ref[i]-y[0][i]));
                    device=std::max(device,std::abs(ref[i]-y[1][i]));
                }
                printf("reference round=%d cpu_err=%.8f device_err=%.8f\n",r,cpu,device);
                if (device>0.002f) mismatch=true;
            }
            if (maxDiff>(head ? 0.004f : 0.002f)) mismatch=true;
            wins+=med[1]<med[0];
        }
        if (digits) printf("digits=%s cpu=%d candidate=%d total=%d\n",digits,hits[0],hits[1],seen);
        if (mismatch) return 5;
        printf("%s %s%s wins=%d/%d\n",argv[1],pattern,automatic ? " default" : "",wins,rounds);
    }
}
