// SPDX-License-Identifier: BSD-2-Clause-Patent
/* Exercise the internal loader without a service connection or DSP. */
#include "libcdsprpc.c"
#include <assert.h>
#ifdef NDEBUG
#error "The loader checks require assertions"
#endif

static void image(const char *path, unsigned char arch, unsigned char marker)
{
    unsigned char header[52] = {0x7f, 'E','L','F',1,1,[18]=164,[36]=arch,[51]=marker};
    FILE *f = fopen(path, "wb");
    assert(f && fwrite(header, sizeof header, 1, f) == 1);
    assert(!fclose(f));
}

static void expect(int rc, unsigned marker)
{
    struct baldur_host_image im = {0};
    assert(load_registered_htp(&im) == rc);
    if (!rc) assert(im.len == 52 && ((unsigned char *)im.data)[51] == marker);
    else assert(!im.data && !im.len);
    free(im.data);
}

int main(void)
{
    char dir[] = "/tmp/nh-names.XXXXXX";
    assert(mkdtemp(dir) && !chdir(dir));
    assert(!setenv("NATIVE_HEXAGON_DIR", ".", 1));
    g_target = nh_target_for_id(0x01008c73U);
    assert(g_target && !mkdir("v73", 0700));
    expect(AEE_ENOSUCH, 0);
    const char *paths[] = {"libbaldur_htp_skel.so", "libqcom_htp_skel.so",
                           "v73/libbaldur_htp_skel.so", "v73/libqcom_htp_skel.so"};
    for (unsigned i=0; i<4; ++i) {
        image(paths[i], 0x73, i);
        expect(AEE_SUCCESS, i);
    }
    image(paths[3], 0x81, 4);
    expect(AEE_EBADPARM, 0);
    for (unsigned i=0; i<4; ++i) assert(!unlink(paths[i]));
    assert(!rmdir("v73") && !chdir("/") && !rmdir(dir));
    puts("PASS: HTP filename precedence and wrong-target rejection");
    return 0;
}
