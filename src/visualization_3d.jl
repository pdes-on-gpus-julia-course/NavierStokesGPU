# visualization_3d.jl
# Disclaimer: the geometry part of this file was written with the assistance of Claude

# Fallback / Generic shape plotter
function plot_geometry!(ax, geom)
    # If a compound shape is used, plot each sub-shape recursively
    if hasfield(typeof(geom), :shapes)
        for s in geom.shapes
            plot_geometry!(ax, s)
        end
    end
end

function plot_geometry!(ax, geom::Cylinder)
    poly!(ax, Circle(Point2f(geom.center[1], geom.center[2]), geom.radius); color=:white)
end

function plot_geometry!(ax, geom::Ellipse)
    rx, ry = geom.radii
    theta = deg2rad(geom.angle_deg)
    # Generate points for a rotated ellipse outline
    phi = range(0, 2π, length=100)
    pts = [Point2f(geom.center[1] + rx * cos(p) * cos(theta) - ry * sin(p) * sin(theta),
                   geom.center[2] + rx * cos(p) * sin(theta) + ry * sin(p) * cos(theta)) for p in phi]
    poly!(ax, pts; color=:white)
end

function plot_geometry!(ax, geom::Rectangle)
    w, h = geom.width, geom.height
    cx, cy = geom.center
    theta = deg2rad(geom.angle_deg)
    
    # Local unrotated corners
    corners = [(-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)]
    # Rotate and translate corners
    pts = [Point2f(cx + x * cos(theta) - y * sin(theta),
                   cy + x * sin(theta) + y * cos(theta)) for (x, y) in corners]
    poly!(ax, pts; color=:white)
end

function plot_geometry!(ax, geom::Airfoil)
    # Approximate or plot points along the NACA 0012 profile contour
    chord = geom.chord
    x_off, y_off = geom.center
    theta = deg2rad(geom.angle_deg)
    
    nx_pts = 100
    t_vals = range(0.0, 1.0, length=nx_pts)
    upper_pts = Point2f[]
    lower_pts = Point2f[]
    
    for t in t_vals
        xc_coord = t # Normalized chord coordinate (0 to 1)
        
        yt_half = 0.5946 * (0.2969 * sqrt(max(xc_coord, 0.0)) - 
                            0.1260 * xc_coord - 
                            0.3516 * xc_coord^2 + 
                            0.2843 * xc_coord^3 - 
                            0.1036 * xc_coord^4) * chord
        
        # Physical local coordinates scaled by chord
        xu, yu = t * chord, yt_half
        xl, yl = t * chord, -yt_half
        
        # Rotate and translate upper surface
        push!(upper_pts, Point2f(x_off + xu * cos(theta) - yu * sin(theta),
                                 y_off + xu * sin(theta) + yu * cos(theta)))
        
        # Rotate and translate lower surface
        push!(lower_pts, Point2f(x_off + xl * cos(theta) - yl * sin(theta),
                                 y_off + xl * sin(theta) + yl * cos(theta)))
    end
    
    full_profile = vcat(upper_pts, reverse(lower_pts))
    poly!(ax, full_profile; color=:white)
end

function plot_geometry!(ax, geom::CompoundShape)
    for shape in geom.shapes
        plot_geometry!(ax, shape)
    end
end

function init_viz(xc, yc, Vc, Ωz, P, geometry)
    fig = Figure(size=(600, 900))
    ax  = (Axis(fig[1, 1][1, 1]; aspect=DataAspect(), title="|V|"),
           Axis(fig[2, 1][1, 1]; aspect=DataAspect(), title="Ωz"),
           Axis(fig[3, 1][1, 1]; aspect=DataAspect(), title="P"))
    plt = (heatmap!(ax[1], xc, yc, Vc; colormap=:turbo),
           heatmap!(ax[2], xc, yc, Ωz; colormap=:vik, colorrange=(-10, 10)),
           heatmap!(ax[3], xc, yc, P; colormap=:roma))
           
    for i in 1:3
        plot_geometry!(ax[i], geometry)
        Colorbar(fig[i, 1][1, 2], plt[i])
    end
    display(fig)
    anim = VideoStream(fig)
    return fig, plt, anim
end

@views function update_viz!(plt, anim, Vc, Ωz, P)
    plt[1][3][] = Vc
    plt[2][3][] = Ωz
    plt[3][3][] = P
    recordframe!(anim)
    return nothing
end

function save_viz(anim; filename="out/navier_stokes_2d.mp4")
    dir = dirname(filename)
    if !isempty(dir)
        mkpath(dir)
    end
    return save(filename, anim)
end

@views function compute_viz_fields!(Vc, Ωz, Vx, Vy, dx, dy)
    uc = 0.5 .* (Vx[1:end-1, :] .+ Vx[2:end, :])   # (nx+2, ny+2), includes ghost cells
    vc = 0.5 .* (Vy[:, 1:end-1] .+ Vy[:, 2:end])
    @. Vc = sqrt(uc[2:end-1, 2:end-1]^2 + vc[2:end-1, 2:end-1]^2)
    @. Ωz = (vc[3:end, 2:end-1] - vc[1:end-2, 2:end-1]) / (2dx) -
            (uc[2:end-1, 3:end] - uc[2:end-1, 1:end-2]) / (2dy)
    return nothing
end