// Utilidades compartidas por los adaptadores en C/C++.
//
// Protocolo común a todos los adaptadores (también los de JS, Swift, PostScript y Python):
//
//   ADAPTADOR FICHERO.pdf LADO_PX PREFIJO PAGINA [PAGINA...]
//
// Abre el PDF una sola vez y dibuja cada página pedida con el lado mayor a LADO_PX, en PREFIJO_pN.ppm.
// Por la salida estándar va una línea JSON por paso, en cuanto termina (el orquestador corta por tiempo
// y se queda con lo que haya llegado):
//
//   {"paso":"motor","nombre":"PDFium","version":"..."}
//   {"paso":"abrir","s":0.003,"paginas":1000000}
//   {"paso":"pagina","n":1,"s":3.31,"pt":[612,792],"px":[773,1000]}
//   {"paso":"pagina","n":1025,"error":"..."}
//
// "s" es tiempo de reloj del paso; escribir el PPM queda fuera de la medición.
#pragma once
#include <stdio.h>
#include <time.h>

static double ahora(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

// Escribe s como cadena JSON (con comillas).
static void json_str(const char *s) {
    putchar('"');
    for (; s && *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { putchar('\\'); putchar(c); }
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}

static void evento_motor(const char *nombre, const char *version) {
    printf("{\"paso\":\"motor\",\"nombre\":"); json_str(nombre);
    printf(",\"version\":"); json_str(version); printf("}\n");
    fflush(stdout);
}

static void evento_error(const char *paso, int n, const char *msg) {
    printf("{\"paso\":\"%s\"", paso);
    if (n > 0) printf(",\"n\":%d", n);
    printf(",\"error\":"); json_str(msg); printf("}\n");
    fflush(stdout);
}

static void evento_abrir(double s, int paginas) {
    printf("{\"paso\":\"abrir\",\"s\":%.6f,\"paginas\":%d}\n", s, paginas);
    fflush(stdout);
}

static void evento_pagina(int n, double s, double wpt, double hpt, int wpx, int hpx) {
    printf("{\"paso\":\"pagina\",\"n\":%d,\"s\":%.6f,\"pt\":[%.3f,%.3f],\"px\":[%d,%d]}\n", n, s, wpt, hpt, wpx, hpx);
    fflush(stdout);
}

// Tamaño en píxeles con el lado mayor a `lado`.
static inline void encajar(double w, double h, int lado, int *wpx, int *hpx) {
    if (w >= h) { *wpx = lado; *hpx = (int)(lado * h / w + 0.5); }
    else { *hpx = lado; *wpx = (int)(lado * w / h + 0.5); }
    if (*wpx < 1) *wpx = 1;
    if (*hpx < 1) *hpx = 1;
}

static void ruta_ppm(char *buf, size_t tam, const char *prefijo, int n) {
    snprintf(buf, tam, "%s_p%d.ppm", prefijo, n);
}
