// Our stand-in for Wallpaper Engine's `common_vertex.h`.
//
// Its helpers build tangent space for lit 3D models. The five shaders in the library that include it (the stock `flag`
// and the `tint`s of four workshop visualisers) call none of them, so what they need is for the include to resolve and
// for the macros every vertex shader uses.

#ifndef WE_COMMON_VERTEX_H
#define WE_COMMON_VERTEX_H

#include "common.h"

#endif
