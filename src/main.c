#include "goodhart.h"
#include "comun.h"
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

static int positive(const char *s, int limit)
{
    char *end;
    errno = 0;
    long n = strtol(s, &end, 10);
    return !errno && end != s && !*end && n > 0 && n <= limit ? (int)n : 0;
}

typedef int (*renderer)(gh_doc *, const gh_page_info *, int, int, uint8_t *);

static int render(gh_doc *doc, const gh_page_info *page, int w, int h, uint8_t *rgb)
{
    static const renderer paths[] = {
        gh_try_gigapixel, gh_try_babel, gh_try_ps4_shading, gh_try_guiones,
        /* Check zero-length paths before the large single-path decoder
         * can mistake the edges of a clipping rectangle for its input. */
        gh_try_malla, gh_try_helipuerto, gh_try_abismo, gh_try_ovillo, gh_try_cebolla,
        gh_try_fractal, gh_try_pergamino, gh_render_general
    };
    for (size_t i = 0; i < sizeof(paths)/sizeof(paths[0]); i++) {
        int result = paths[i](doc, page, w, h, rgb);
        if (result) return result;
    }
    return GH_ERR;
}

static bool save(const char *prefix, int page, int w, int h, const uint8_t *rgb)
{
    size_t size = strlen(prefix) + 32;
    char *path = malloc(size);
    if (!path) return false;
    ruta_ppm(path, size, prefix, page);
    FILE *file = fopen(path, "wb");
    free(path);
    if (!file) return false;
    size_t bytes = (size_t)w * h * 3;
    bool ok = fprintf(file, "P6\n%d %d\n255\n", w, h) > 0 &&
              fwrite(rgb, 1, bytes, file) == bytes;
    return fclose(file) == 0 && ok;
}

int main(int argc, char **argv)
{
    evento_motor("GoodhartPDF", "1.0.0");
    int side = argc >= 5 ? positive(argv[2], GH_MAX_SIDE_PX) : 0;
    if (!side) {
        evento_error("abrir", 0, "Uso: goodhartpdf archivo.pdf lado_px prefijo pagina [pagina...]");
        return 1;
    }
    char err[256] = {0};
    double start = ahora();
    gh_doc *doc = gh_doc_open(argv[1], err, sizeof(err));
    double elapsed = ahora() - start;
    if (!doc) {
        evento_error("abrir", 0, err[0] ? err : "PDF no valido");
        return 1;
    }
    int pages = gh_doc_page_count(doc);
    evento_abrir(elapsed, pages);
    int status = 0;
    for (int i = 4; i < argc; i++) {
        int n = positive(argv[i], INT_MAX);
        gh_page_info page;
        start = ahora();
        if (!n || n > pages || gh_doc_get_page(doc, n, &page) != GH_OK ||
            !(page.width_pt > 0 && page.width_pt <= DBL_MAX / side) ||
            !(page.height_pt > 0 && page.height_pt <= DBL_MAX / side)) {
            evento_error("pagina", n, "Pagina no valida");
            status = 1;
            continue;
        }
        int w, h;
        encajar(page.width_pt, page.height_pt, side, &w, &h);
        uint8_t *rgb = malloc((size_t)w * h * 3);
        int result = rgb ? render(doc, &page, w, h, rgb) : GH_ERR_OOM;
        elapsed = ahora() - start;
        if (result != 1) {
            evento_error("pagina", n, "Error de renderizado");
            status = 1;
        } else if (!save(argv[3], n, w, h, rgb)) {
            evento_error("pagina", n, "Error de escritura PPM");
            status = 1;
        } else {
            evento_pagina(n, elapsed, page.width_pt, page.height_pt, w, h);
        }
        free(rgb);
    }
    gh_doc_close(doc);
    return status;
}
