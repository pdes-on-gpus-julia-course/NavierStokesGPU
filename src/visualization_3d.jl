# visualization_3d.jl

# 2D slices through the 3D fields
# NaN where the geometry covers the slice, so it is drawn white
mask_slice(A, mask) = ifelse.(mask, NaN, A)
"""
init_viz(xc, yc, zc, geometry)

Set up |V|, Ωz and P on the mid-depth x-y plane and |V| on the mid-height x-z plane.
"""
function init_viz(xc, yc, zc, geometry)
    k, j = length(zc) ÷ 2 + 1, length(yc) ÷ 2 + 1
    mask_xy = [is_covered(geometry, x, y, zc[k]) for x in xc, y in yc]
    mask_xz = [is_covered(geometry, x, yc[j], z) for x in xc, z in zc]

    fig = Figure(size=(700, 1100))
    titles = ("|V|, x-y", "Ωz, x-y", "P, x-y", "|V|, x-z")
    ax = [Axis(fig[i, 1]; aspect=DataAspect(), title=titles[i]) for i in 1:4]
    data = [Observable(zeros(length(xc), length(yc))) for _ in 1:3]
    push!(data, Observable(zeros(length(xc), length(zc))))
    hm = (heatmap!(ax[1], xc, yc, data[1]; colormap=:turbo, nan_color=:white),
          heatmap!(ax[2], xc, yc, data[2]; colormap=:vik, colorrange=(-10, 10), nan_color=:white),
          heatmap!(ax[3], xc, yc, data[3]; colormap=:roma, nan_color=:white),
          heatmap!(ax[4], xc, zc, data[4]; colormap=:turbo, nan_color=:white))
    for i in 1:4
        Colorbar(fig[i, 2], hm[i])
    end
    display(fig)
    anim = VideoStream(fig)
    return fig, (; data, hm, k, j, mask_xy, mask_xz), anim
end

@views function update_viz!(plt, anim, Vc, Ωz, P)
    plt.data[1][] = mask_slice(Vc[:, :, plt.k], plt.mask_xy)
    plt.data[2][] = mask_slice(Ωz[:, :, plt.k], plt.mask_xy)
    plt.data[3][] = mask_slice(P[:, :, plt.k], plt.mask_xy)
    plt.data[4][] = mask_slice(Vc[:, plt.j, :], plt.mask_xz)
    recordframe!(anim)
    return nothing
end

function save_viz(anim; filename="out/navier_stokes_3d.mp4")
    dir = dirname(filename)
    if !isempty(dir)
        mkpath(dir)
    end
    return save(filename, anim)
end

@views function compute_velocity_centers!(Uc, Vcy, Wc, Vx, Vy, Vz)
    @. Uc  = 0.5 * (Vx[2:end-2, 2:end-1, 2:end-1] + Vx[3:end-1, 2:end-1, 2:end-1])
    @. Vcy = 0.5 * (Vy[2:end-1, 2:end-2, 2:end-1] + Vy[2:end-1, 3:end-1, 2:end-1])
    @. Wc  = 0.5 * (Vz[2:end-1, 2:end-1, 2:end-2] + Vz[2:end-1, 2:end-1, 3:end-1])
    return nothing
end

@views function compute_viz_fields!(Vc, Ωz, Vx, Vy, Vz, dx, dy)
    uc = 0.5 .* (Vx[1:end-1, :, :] .+ Vx[2:end, :, :])   # cell centres, including ghost cells
    vc = 0.5 .* (Vy[:, 1:end-1, :] .+ Vy[:, 2:end, :])
    wc = 0.5 .* (Vz[:, :, 1:end-1] .+ Vz[:, :, 2:end])
    @. Vc = sqrt(uc[2:end-1, 2:end-1, 2:end-1]^2 + vc[2:end-1, 2:end-1, 2:end-1]^2 + wc[2:end-1, 2:end-1, 2:end-1]^2)
    @. Ωz = (vc[3:end, 2:end-1, 2:end-1] - vc[1:end-2, 2:end-1, 2:end-1]) / (2dx) -
            (uc[2:end-1, 3:end, 2:end-1] - uc[2:end-1, 1:end-2, 2:end-1]) / (2dy)
    return nothing
end

# ParaView output
# One .vtr file with cell data and a .pvd file linking them as time series
# Open `navier_stokes_3d.pvd` in ParaView

"""
    init_vtk(vtk_dir, xv, yv, zv, xc, yc, zc, geometry)

Create the output directory and the time series. `xv, yv, zv` are the global cell vertices and
`xc, yc, zc` the global cell centres. The `solid` mask is computed once from `geometry`.
"""
function init_vtk(vtk_dir, xv, yv, zv, xc, yc, zc, geometry)
    mkpath(vtk_dir)
    pvd   = paraview_collection(joinpath(vtk_dir, "navier_stokes_3d"))
    solid = [is_covered(geometry, x, y, z) ? 1.0 : 0.0 for x in xc, y in yc, z in zc]
    return (; pvd, dir=vtk_dir, xv=collect(xv), yv=collect(yv), zv=collect(zv), solid)
end

"""
    update_vtk!(vtk, it, t, Vc, Ωz, P, Uc, Vcy, Wc)

Write the global fields of time step `it` (time `t`) and add the file to the time series.
`Uc, Vcy, Wc` are the velocity components in the cell centres.
"""
function update_vtk!(vtk, it, t, Vc, Ωz, P, Uc, Vcy, Wc)
    V = zeros(3, size(Vc)...)       # vector field: components along the first dimension
    V[1, :, :, :] .= Uc
    V[2, :, :, :] .= Vcy
    V[3, :, :, :] .= Wc
    vtk_grid(joinpath(vtk.dir, @sprintf("fields_%06d", it)), vtk.xv, vtk.yv, vtk.zv) do f
        vtk_cell_data(f, Vc, "Vc")
        vtk_cell_data(f, Ωz, "Ωz")
        vtk_cell_data(f, P, "P")
        vtk_cell_data(f, V, "V")
        vtk_cell_data(f, vtk.solid, "solid")
        vtk.pvd[t] = f
    end
    return nothing
end