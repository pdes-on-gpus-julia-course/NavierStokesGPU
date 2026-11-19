function init_viz(xc, yc, xv, yv, Vc, Ωz, P, xi, yi, ri)
    fig = Figure(size=(600, 900))
    ax  = (Axis(fig[1, 1][1, 1]; aspect=DataAspect(), title="|V|"),
           Axis(fig[2, 1][1, 1]; aspect=DataAspect(), title="Ωz"),
           Axis(fig[3, 1][1, 1]; aspect=DataAspect(), title="P"))
    plt = (heatmap!(ax[1], xc, yc, Vc; colormap=:turbo, colorrange=(0.0, 10.0)),
           heatmap!(ax[2], xv[2:end-1], yv[2:end-1], Ωz; colormap=:vik, colorrange=(-10, 10)),
           heatmap!(ax[3], xc, yc, P; colormap=:roma))
    for i in 1:3
        poly!(ax[i], Circle(Point2f(xi, yi), ri); color=:white)
        Colorbar(fig[i, 1][1, 2], plt[i])
    end
    display(fig)
    anim = VideoStream(fig)
    return fig, plt, anim
end

@views function update_viz!(plt, anim, Vc, Ωz, P, Vx, Vy, dx, dy)
    @. Vc = sqrt((0.5 * (Vx[1:end-1, :] + Vx[2:end, :]))^2 + (0.5 * (Vy[:, 1:end-1] + Vy[:, 2:end]))^2)
    @. Ωz = (Vy[2:end, 2:end-1] - Vy[1:end-1, 2:end-1]) / dx - (Vx[2:end-1, 2:end] - Vx[2:end-1, 1:end-1]) / dy
    plt[1][3][] = Vc
    plt[2][3][] = Ωz
    plt[3][3][] = P
    recordframe!(anim)
    return nothing
end

function save_viz(anim, filename="out/navier_stokes_2d.mp4")
    dir = dirname(filename)
    if !isempty(dir)
        mkpath(dir)
    end
    return save(filename, anim)
end
