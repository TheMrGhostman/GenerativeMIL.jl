
function plot_mnist_sample(x)
    θ = π/2  # 90 stupňů v radiánech
    R = [cos(θ) -sin(θ); sin(θ)  cos(θ)]
    x = R * x
    scatter(x[2, :], x[1, :])
end

function plot_mnist_sample(ax::Axis, x)
    θ = π/2  # 90 stupňů v radiánech
    R = [cos(θ) -sin(θ); sin(θ)  cos(θ)]
    x = R * x
    scatter!(ax, x[2, :], x[1, :])
end

function plot_mnist_samples(x, n=6)
    fig = Figure(size = (300, 300 * n))
    ax = [Axis(fig[i, 1], aspect = 1) for i in 1:n]
    for i in 1:n
        plot_mnist_sample(ax[i], x[:, :, i])
    end
    display(fig)
end

function plot_mnist_samples(x::T, y::T, n=6) where T
    fig = Figure(size = (300 * 2, 300 * n))
    #ax = [[Axis(fig[i, j], aspect = 1) for j in 1:2] for i in 1:n]
    for i in 1:n
        plot_mnist_sample(Axis(fig[i, 1], aspect = 1, title="Ground Truth") , x[:, :, i])
        plot_mnist_sample(Axis(fig[i, 2], aspect = 1, title="Reconstruction") , y[:, :, i])
    end
    display(fig)
    fig
end