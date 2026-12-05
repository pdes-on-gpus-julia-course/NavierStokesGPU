# src/geometry_3d.jl

# this file defines geometry objects that can be inserted into the grid
# multiple can be fused into a composite shape

# Disclaimer: this file was created with assistance from Claude
# src/geometry.jl

"""
    AbstractGeometry

Supertype of all obstacles you can place in the channel.
"""
abstract type AbstractGeometry end

"""
    Cylinder(radius, center)

Circle with `radius` and 'height' around `center = (x, y, z)`. Uses exact face fractions, so the boundary is smooth.
"""
struct Cylinder <: AbstractGeometry
    radius::Float64
    height::Float64
    center::Tuple{Float64, Float64}
end

"""
    Airfoil(chord, angle_deg, center)

NACA 0012 profile with chord length `chord` and angle of attack `angle_deg`. `center` is the leading edge.
"""
struct Airfoil <: AbstractGeometry
    chord::Float64
    angle_deg::Float64
    center::Tuple{Float64, Float64}
end

"""
    Ellipse((rx, ry), angle_deg, center)

Ellipse with radii `(rx, ry)`, rotated by `angle_deg` around `center`.
"""
struct Ellipse <: AbstractGeometry
    radii::Tuple{Float64, Float64} # (rx, ry)
    angle_deg::Float64
    center::Tuple{Float64, Float64}
end

"""
    Rectangle(width, height, angle_deg, center)

Rectangle rotated by `angle_deg` around `center`.
"""
struct Rectangle <: AbstractGeometry
    width::Float64
    height::Float64
    angle_deg::Float64
    center::Tuple{Float64, Float64}
end

"""
    CompoundShape(shapes)

Union of several shapes, e.g. `CompoundShape([Cylinder(1.0, (-5.0, 1.5)), Cylinder(1.0, (-5.0, -1.5))])`.
"""
struct CompoundShape <: AbstractGeometry
    shapes::Vector{AbstractGeometry}
end

# --- 1. Cylinder Kernels ---
@parallel_indices (ix, iy) function compute_cylinder_x!(ωx, xv, yc, xi, yi, ri, dy)
    if ix <= size(ωx, 1) && iy <= size(ωx, 2)
        x = xv[ix]
        y = yc[iy]
        hx = sqrt(max(ri^2 - (x - xi)^2, 0.0))
        overlap = max(min(y + dy / 2, yi + hx) - max(y - dy / 2, yi - hx), 0.0)
        ωx[ix, iy] = 1.0 - overlap / dy
    end
    return nothing
end

@parallel_indices (ix, iy) function compute_cylinder_y!(ωy, xc, yv, xi, yi, ri, dx)
    if ix <= size(ωy, 1) && iy <= size(ωy, 2)
        x = xc[ix]
        y = yv[iy]
        hy = sqrt(max(ri^2 - (y - yi)^2, 0.0))
        overlap = max(min(x + dx / 2, xi + hy) - max(x - dx / 2, xi - hy), 0.0)
        ωy[ix, iy] = 1.0 - overlap / dx
        
    end
    return nothing
end

"""
    compute_fractions!(ωx, ωy, geom, xc, yc, xv, yv, dx, dy)

Fill the face fluid fractions `ωx` and `ωy` for `geom`.
A value of 1 means the face is open, 0 means the shape covers it.
"""
function compute_fractions!(ωx, ωy, geom::Cylinder, xc, yc, xv, yv, dx, dy)
    xi, yi = geom.center
    ri = geom.radius
    @parallel (1:size(ωx, 1), 1:size(ωx, 2)) compute_cylinder_x!(ωx, xv, yc, xi, yi, ri, dy)
    @parallel (1:size(ωy, 1), 1:size(ωy, 2)) compute_cylinder_y!(ωy, xc, yv, xi, yi, ri, dx)
    return nothing
end

# --- 2. Ellipse Kernels ---
@parallel_indices (ix, iy) function compute_ellipse_x!(ωx, xv, yc, rx, ry, cos_t, sin_t, x_off, y_off)
    if ix <= size(ωx, 1) && iy <= size(ωx, 2)
        x = xv[ix]
        y = yc[iy]
        xt =  (x - x_off) * cos_t + (y - y_off) * sin_t
        yt = -(x - x_off) * sin_t + (y - y_off) * cos_t
        ωx[ix, iy] = ((xt / rx)^2 + (yt / ry)^2 <= 1.0) ? 0.0 : 1.0
    end
    return nothing
end

@parallel_indices (ix, iy) function compute_ellipse_y!(ωy, xc, yv, rx, ry, cos_t, sin_t, x_off, y_off)
    if ix <= size(ωy, 1) && iy <= size(ωy, 2)
        x = xc[ix]
        y = yv[iy]
        xt =  (x - x_off) * cos_t + (y - y_off) * sin_t
        yt = -(x - x_off) * sin_t + (y - y_off) * cos_t
        ωy[ix, iy] = ((xt / rx)^2 + (yt / ry)^2 <= 1.0) ? 0.0 : 1.0
    end
    return nothing
end

function compute_fractions!(ωx, ωy, geom::Ellipse, xc, yc, xv, yv, dx, dy)
    rx, ry = geom.radii
    x_off, y_off = geom.center
    theta = deg2rad(geom.angle_deg)
    cos_t, sin_t = cos(theta), sin(theta)

    @parallel (1:size(ωx, 1), 1:size(ωx, 2)) compute_ellipse_x!(ωx, xv, yc, rx, ry, cos_t, sin_t, x_off, y_off)
    @parallel (1:size(ωy, 1), 1:size(ωy, 2)) compute_ellipse_y!(ωy, xc, yv, rx, ry, cos_t, sin_t, x_off, y_off)
    return nothing
end

# --- 3. Rectangle Kernels ---
@parallel_indices (ix, iy) function compute_rectangle_x!(ωx, xv, yc, w, h, cos_t, sin_t, x_off, y_off)
    if ix <= size(ωx, 1) && iy <= size(ωx, 2)
        x = xv[ix]
        y = yc[iy]
        xt =  (x - x_off) * cos_t + (y - y_off) * sin_t
        yt = -(x - x_off) * sin_t + (y - y_off) * cos_t
        ωx[ix, iy] = (abs(xt) <= w / 2.0 && abs(yt) <= h / 2.0) ? 0.0 : 1.0
    end
    return nothing
end

@parallel_indices (ix, iy) function compute_rectangle_y!(ωy, xc, yv, w, h, cos_t, sin_t, x_off, y_off)
    if ix <= size(ωy, 1) && iy <= size(ωy, 2)
        x = xc[ix]
        y = yv[iy]
        xt =  (x - x_off) * cos_t + (y - y_off) * sin_t
        yt = -(x - x_off) * sin_t + (y - y_off) * cos_t
        ωy[ix, iy] = (abs(xt) <= w / 2.0 && abs(yt) <= h / 2.0) ? 0.0 : 1.0
    end
    return nothing
end

function compute_fractions!(ωx, ωy, geom::Rectangle, xc, yc, xv, yv, dx, dy)
    w, h = geom.width, geom.height
    x_off, y_off = geom.center
    theta = deg2rad(geom.angle_deg)
    cos_t, sin_t = cos(theta), sin(theta)

    @parallel (1:size(ωx, 1), 1:size(ωx, 2)) compute_rectangle_x!(ωx, xv, yc, w, h, cos_t, sin_t, x_off, y_off)
    @parallel (1:size(ωy, 1), 1:size(ωy, 2)) compute_rectangle_y!(ωy, xc, yv, w, h, cos_t, sin_t, x_off, y_off)
    return nothing
end

# --- 4. Airfoil Kernels ---
# (NACA 0012 Profile with Angle of Attack)
@inline function naca0012_inside(x, y, chord, cos_t, sin_t, x_off, y_off)
    xt =  (x - x_off) * cos_t + (y - y_off) * sin_t
    yt = -(x - x_off) * sin_t + (y - y_off) * cos_t
    xc_coord = xt / chord
    if xc_coord < 0.0 || xc_coord > 1.0
        return false
    end
    yt_half = 0.5946 * (0.2969 * sqrt(max(xc_coord, 0.0)) - 
                        0.1260 * xc_coord - 
                        0.3516 * xc_coord^2 + 
                        0.2843 * xc_coord^3 - 
                        0.1036 * xc_coord^4) * chord
    return abs(yt) <= yt_half
end

@parallel_indices (ix, iy) function compute_airfoil_x!(ωx, xv, yc, chord, cos_t, sin_t, x_off, y_off)
    if ix <= size(ωx, 1) && iy <= size(ωx, 2)
        x = xv[ix]
        y = yc[iy]
        ωx[ix, iy] = naca0012_inside(x, y, chord, cos_t, sin_t, x_off, y_off) ? 0.0 : 1.0
    end
    return nothing
end

@parallel_indices (ix, iy) function compute_airfoil_y!(ωy, xc, yv, chord, cos_t, sin_t, x_off, y_off)
    if ix <= size(ωy, 1) && iy <= size(ωy, 2)
        x = xc[ix]
        y = yv[iy]
        ωy[ix, iy] = naca0012_inside(x, y, chord, cos_t, sin_t, x_off, y_off) ? 0.0 : 1.0
    end
    return nothing
end

function compute_fractions!(ωx, ωy, geom::Airfoil, xc, yc, xv, yv, dx, dy)
    chord = geom.chord
    x_off, y_off = geom.center
    theta = deg2rad(geom.angle_deg)
    cos_t, sin_t = cos(theta), sin(theta)

    @parallel (1:size(ωx, 1), 1:size(ωx, 2)) compute_airfoil_x!(ωx, xv, yc, chord, cos_t, sin_t, x_off, y_off)
    @parallel (1:size(ωy, 1), 1:size(ωy, 2)) compute_airfoil_y!(ωy, xc, yv, chord, cos_t, sin_t, x_off, y_off)
    return nothing
end

# --- 5. Compound Shape (CSG Union via Minimum Fluid Fraction) ---
function compute_fractions!(ωx, ωy, geom::CompoundShape, xc, yc, xv, yv, dx, dy)
    fill!(ωx, 1.0)
    fill!(ωy, 1.0)

    ωx_temp = similar(ωx)
    ωy_temp = similar(ωy)

    for shape in geom.shapes
        fill!(ωx_temp, 1.0)
        fill!(ωy_temp, 1.0)
        
        compute_fractions!(ωx_temp, ωy_temp, shape, xc, yc, xv, yv, dx, dy)
        
        @. ωx = min(ωx, ωx_temp)
        @. ωy = min(ωy, ωy_temp)
    end
    return nothing
end
