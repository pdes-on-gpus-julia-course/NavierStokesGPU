# src/geometry_3d.jl

# this file defines 3D geometry objects that can be inserted into the grid
# multiple can be fused into a composite shape

# Disclaimer: this file was created with assistance from Claude

# Face fraction layout on the staggered grid:
#   ωx: (nx+1, ny,   nz  ) at (xv, yc, zc)
#   ωy: (nx,   ny+1, nz  ) at (xc, yv, zc)
#   ωz: (nx,   ny,   nz+1) at (xc, yc, zv)
# Requires @init_parallel_stencil(..., Float64, 3)

"""
    AbstractGeometry

Supertype of all obstacles you can place in the channel.
"""
abstract type AbstractGeometry end

"""
    Cylinder(radius, height, center)

Finite cylinder with its axis along z, centered at `center = (x, y, z)`.
"""
struct Cylinder <: AbstractGeometry
    radius::Float64
    height::Float64
    center::NTuple{3, Float64}
end

"""
    Airfoil(chord, span, angle_deg, center)

NACA 0012 profile in the x-y plane, extruded along z over `span`.
`center` is the leading edge at mid-span. `angle_deg` rotates counterclockwise about z.
"""
struct Airfoil <: AbstractGeometry
    chord::Float64
    span::Float64
    angle_deg::Float64
    center::NTuple{3, Float64}
end

"""
    Ellipsoid((rx, ry, rz), angle_deg, center)

Ellipsoid with radii `(rx, ry, rz)`, rotated by `angle_deg` about the z axis through `center`.
"""
struct Ellipsoid <: AbstractGeometry
    radii::NTuple{3, Float64}
    angle_deg::Float64
    center::NTuple{3, Float64}
end

"""
    Cuboid(width, height, depth, angle_deg, center)

Cuboid with extents along x, y, z, rotated by `angle_deg` about the z axis through `center`.
"""
struct Cuboid <: AbstractGeometry
    width::Float64
    height::Float64
    depth::Float64
    angle_deg::Float64
    center::NTuple{3, Float64}
end

"""
    CompoundShape(shapes)

Union of several shapes.
"""
struct CompoundShape <: AbstractGeometry
    shapes::Vector{AbstractGeometry}
end

# --- Helpers ---
# Length of the overlap between the intervals [a1, a2] and [b1, b2]
@inline interval_overlap(a1, a2, b1, b2) = max(min(a2, b2) - max(a1, b1), 0.0)

# Global coordinates -> body coordinates (rotation about z)
@inline function to_body(x, y, z, center, cos_t, sin_t)
    X, Y, Z = x - center[1], y - center[2], z - center[3]
    return (X * cos_t + Y * sin_t, -X * sin_t + Y * cos_t, Z)
end

# Remove round-off, so covered faces are exactly 0 (important for the preconditioner)
@inline snap(ω) = ω < 1e-10 ? 0.0 : min(ω, 1.0)

# --- 1. Point-inside tests ---
@inline function is_inside(g::Ellipsoid, xt, yt, zt)
    rx, ry, rz = g.radii
    return (xt / rx)^2 + (yt / ry)^2 + (zt / rz)^2 <= 1.0
end

@inline function is_inside(g::Cuboid, xt, yt, zt)
    return abs(xt) <= g.width / 2 && abs(yt) <= g.height / 2 && abs(zt) <= g.depth / 2
end

@inline function is_inside(g::Airfoil, xt, yt, zt)
    s = xt / g.chord
    if s < 0.0 || s > 1.0 || abs(zt) > g.span / 2
        return false
    end
    half = 0.5946 * (0.2969 * sqrt(s) - 0.1260 * s - 0.3516 * s^2 +
                     0.2843 * s^3 - 0.1036 * s^4) * g.chord
    return abs(yt) <= half
end

# --- 2. Generic kernel (Ellipsoid, Cuboid, Airfoil), used for all three face arrays ---
@parallel_indices (ix, iy, iz) function compute_inside!(ω, xs, ys, zs, geom, cos_t, sin_t)
    xt, yt, zt = to_body(xs[ix], ys[iy], zs[iz], geom.center, cos_t, sin_t)
    ω[ix, iy, iz] = is_inside(geom, xt, yt, zt) ? 0.0 : 1.0
    return nothing
end

"""
    compute_fractions!(ωx, ωy, ωz, geom, xc, yc, zc, xv, yv, zv, dx, dy, dz)

Fill the face fluid fractions for `geom`.
A value of 1 means the face is open, 0 means the shape covers it.
"""
function compute_fractions!(ωx, ωy, ωz, geom::Union{Ellipsoid, Cuboid, Airfoil},
                            xc, yc, zc, xv, yv, zv, dx, dy, dz)
    theta = deg2rad(geom.angle_deg)
    cos_t, sin_t = cos(theta), sin(theta)

    @parallel (1:size(ωx, 1), 1:size(ωx, 2), 1:size(ωx, 3)) compute_inside!(ωx, xv, yc, zc, geom, cos_t, sin_t)
    @parallel (1:size(ωy, 1), 1:size(ωy, 2), 1:size(ωy, 3)) compute_inside!(ωy, xc, yv, zc, geom, cos_t, sin_t)
    @parallel (1:size(ωz, 1), 1:size(ωz, 2), 1:size(ωz, 3)) compute_inside!(ωz, xc, yc, zv, geom, cos_t, sin_t)
    return nothing
end

# --- 3. Cylinder kernels (fractional faces) ---
# x- and y-faces: the cut is a rectangle, so the area fraction is exact
@parallel_indices (ix, iy, iz) function compute_cylinder_x!(ωx, xv, yc, zc, xi, yi, zi, ri, H, dy, dz)
    hy = sqrt(max(ri^2 - (xv[ix] - xi)^2, 0.0))
    oy = interval_overlap(yc[iy] - dy / 2, yc[iy] + dy / 2, yi - hy, yi + hy)
    oz = interval_overlap(zc[iz] - dz / 2, zc[iz] + dz / 2, zi - H / 2, zi + H / 2)
    ωx[ix, iy, iz] = snap(1.0 - (oy / dy) * (oz / dz))
    return nothing
end

@parallel_indices (ix, iy, iz) function compute_cylinder_y!(ωy, xc, yv, zc, xi, yi, zi, ri, H, dx, dz)
    hx = sqrt(max(ri^2 - (yv[iy] - yi)^2, 0.0))
    ox = interval_overlap(xc[ix] - dx / 2, xc[ix] + dx / 2, xi - hx, xi + hx)
    oz = interval_overlap(zc[iz] - dz / 2, zc[iz] + dz / 2, zi - H / 2, zi + H / 2)
    ωy[ix, iy, iz] = snap(1.0 - (ox / dx) * (oz / dz))
    return nothing
end

# z-faces: circle-rectangle area, exact in y and midpoint quadrature in x
@parallel_indices (ix, iy, iz) function compute_cylinder_z!(ωz, xc, yc, zv, xi, yi, zi, ri, H, dx, dy)
    covered = 0.0
    if abs(zv[iz] - zi) <= H / 2
        nsub = 16
        for k in 1:nsub
            x = xc[ix] - dx / 2 + (k - 0.5) * dx / nsub
            hy = sqrt(max(ri^2 - (x - xi)^2, 0.0))
            covered += interval_overlap(yc[iy] - dy / 2, yc[iy] + dy / 2, yi - hy, yi + hy)
        end
        covered /= nsub * dy
    end
    ωz[ix, iy, iz] = snap(1.0 - covered)
    return nothing
end

function compute_fractions!(ωx, ωy, ωz, geom::Cylinder, xc, yc, zc, xv, yv, zv, dx, dy, dz)
    xi, yi, zi = geom.center
    ri, H = geom.radius, geom.height
    @parallel (1:size(ωx, 1), 1:size(ωx, 2), 1:size(ωx, 3)) compute_cylinder_x!(ωx, xv, yc, zc, xi, yi, zi, ri, H, dy, dz)
    @parallel (1:size(ωy, 1), 1:size(ωy, 2), 1:size(ωy, 3)) compute_cylinder_y!(ωy, xc, yv, zc, xi, yi, zi, ri, H, dx, dz)
    @parallel (1:size(ωz, 1), 1:size(ωz, 2), 1:size(ωz, 3)) compute_cylinder_z!(ωz, xc, yc, zv, xi, yi, zi, ri, H, dx, dy)
    return nothing
end

# --- 4. Compound Shape (union via minimum fluid fraction) ---
function compute_fractions!(ωx, ωy, ωz, geom::CompoundShape, xc, yc, zc, xv, yv, zv, dx, dy, dz)
    fill!(ωx, 1.0)
    fill!(ωy, 1.0)
    fill!(ωz, 1.0)

    ωx_temp, ωy_temp, ωz_temp = similar(ωx), similar(ωy), similar(ωz)

    for shape in geom.shapes
        compute_fractions!(ωx_temp, ωy_temp, ωz_temp, shape, xc, yc, zc, xv, yv, zv, dx, dy, dz)
        @. ωx = min(ωx, ωx_temp)
        @. ωy = min(ωy, ωy_temp)
        @. ωz = min(ωz, ωz_temp)
    end
    return nothing
end

# --- 5. Point test in global coordinates (used for plotting) ---
function is_covered(g::Union{Ellipsoid, Cuboid, Airfoil}, x, y, z)
    theta = deg2rad(g.angle_deg)
    return is_inside(g, to_body(x, y, z, g.center, cos(theta), sin(theta))...)
end

function is_covered(g::Cylinder, x, y, z)
    X, Y, Z = x - g.center[1], y - g.center[2], z - g.center[3]
    return X^2 + Y^2 <= g.radius^2 && abs(Z) <= g.height / 2
end

is_covered(g::CompoundShape, x, y, z) = any(s -> is_covered(s, x, y, z), g.shapes)
