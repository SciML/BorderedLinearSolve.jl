using BorderedLinearSolve
using LinearAlgebra, SparseArrays, Test
using LinearSolve: LUFactorization, KrylovJL_GMRES
using SciMLOperators: FunctionOperator
using SciMLBase: successful_retcode
using StableRNGs: StableRNG

struct BulkOnlyMatrix{T} <: DenseMatrix{T}
    data::Matrix{T}
end

Base.size(A::BulkOnlyMatrix) = size(A.data)
Base.Matrix(A::BulkOnlyMatrix) = copy(A.data)
Base.getindex(::BulkOnlyMatrix, ::Vararg{Int}) = error("scalar indexing is not supported")

# Reference: assemble the bordered matrix and solve it densely. Everything below is
# checked against this rather than against another code path in the package.
function reference(J, b, c, d, f, g)
    M = [Matrix(J) reshape(b, :, 1); reshape(c, 1, :) fill(d, 1, 1)]
    x = M \ vcat(f, g)
    return x[1:length(f)], x[end]
end

@testset "BorderedLinearSolve" begin
    @testset "bordering matches the assembled system" begin
        rng = StableRNG(560)
        for n in (5, 50)
            J = rand(rng, n, n) + n * I
            b = rand(rng, n); c = rand(rng, n); d = 1.5
            f = rand(rng, n); g = 0.7
            vref, σref = reference(J, b, c, d, f, g)

            sol = solve(BorderedLinearProblem(J, b, c, d, f, g), BorderingBLS())
            @test successful_retcode(sol)
            @test sol.v ≈ vref rtol = 1.0e-9
            @test sol.σ ≈ σref rtol = 1.0e-9
        end
    end

    @testset "direct assembly matches too" begin
        rng = StableRNG(561)
        n = 20
        J = rand(rng, n, n) + n * I
        b = rand(rng, n); c = rand(rng, n); d = 2.0
        f = rand(rng, n); g = -0.3
        vref, σref = reference(J, b, c, d, f, g)

        sol = solve(BorderedLinearProblem(J, b, c, d, f, g), DirectBLS())
        @test sol.v ≈ vref rtol = 1.0e-9
        @test sol.σ ≈ σref rtol = 1.0e-9
    end

    @testset "direct assembly preserves promotion and conjugation" begin
        J = Float32[4 3; 1 4]
        b = [0.5, 1.0]
        c = ComplexF32[1 + 2im, -1 + im]
        d = 3.0f0
        f = ComplexF64[3, 4]
        g = 0.5 + 0.25im
        expected = [J b; c' d]
        for op in (J, view(J, :, :), sparse(J))
            prob = BorderedLinearProblem(op, b, c, d, f, g)
            assembled = BorderedLinearSolve._assemble(prob)
            @test eltype(assembled) === eltype(expected) === ComplexF64
            @test assembled == expected
            sol = solve(prob, DirectBLS())
            @test successful_retcode(sol)
            @test vcat(sol.v, sol.σ) ≈ expected \ vcat(f, g)
        end

        empty_state = Float64[]
        empty_prob = BorderedLinearProblem(zeros(0, 0), empty_state, empty_state, 2.0, empty_state, 4.0)
        empty_sol = solve(empty_prob, DirectBLS())
        @test successful_retcode(empty_sol)
        @test isempty(empty_sol.v)
        @test empty_sol.σ ≈ 2.0

        bad_prob = BorderedLinearProblem(zeros(1, 2), b, c, d, f, g)
        @test_throws DimensionMismatch solve(bad_prob, DirectBLS())
    end

    @testset "direct assembly uses bulk conversion for custom dense matrices" begin
        J = [4.0 3.0; 1.0 4.0]
        b, c, f = [0.5, 1.0], [1.0, -1.0], [3.0, 4.0]
        d, g = 3.0, 0.5
        vref, σref = reference(J, b, c, d, f, g)
        prob = BorderedLinearProblem(BulkOnlyMatrix(J), b, c, d, f, g)
        alg = DirectBLS()
        for solve_problem in (p -> solve(p, alg), p -> solve!(init(p, alg)))
            sol = solve_problem(prob)
            @test successful_retcode(sol)
            @test sol.v ≈ vref
            @test sol.σ ≈ σref
        end
    end

    @testset "the inner cache is reused across the two solves" begin
        # This is the reason the package exists, so it is asserted rather than assumed:
        # after the first inner solve the cache is no longer fresh, meaning the second
        # solve reuses the factorization instead of rebuilding it.
        J = [4.0 1.0 2.0; 2.0 5.0 1.0; 1.0 1.0 4.0]
        prob = BorderedLinearProblem(J, [1.0, 0.5, 0.25], [0.5, 0.25, 1.0], 1.0, [0.25, 1.0, 0.5], 0.5)
        cache = init(prob, BorderingBLS(LUFactorization()))
        @test cache.inner.isfresh
        solve!(cache)
        @test !cache.inner.isfresh
    end

    @testset "a sparse J works and keeps J sparse" begin
        n = 60
        J = spdiagm(-1 => -ones(n - 1), 0 => 4ones(n), 1 => -ones(n - 1))
        b = collect(range(0.2, 0.8; length = n))
        c = collect(range(0.7, 0.1; length = n))
        f = collect(range(-0.3, 0.9; length = n))
        d = 1.0; g = 0.25
        vref, σref = reference(J, b, c, d, f, g)

        sol = solve(BorderedLinearProblem(J, b, c, d, f, g), BorderingBLS())
        @test sol.v ≈ vref rtol = 1.0e-8
        @test sol.σ ≈ σref rtol = 1.0e-8
    end

    @testset "an iterative inner solver works" begin
        rng = StableRNG(562)
        n = 40
        J = rand(rng, n, n) + n * I
        b = rand(rng, n); c = rand(rng, n); d = 1.0
        f = rand(rng, n); g = 0.1
        vref, σref = reference(J, b, c, d, f, g)

        sol = solve(
            BorderedLinearProblem(J, b, c, d, f, g),
            BorderingBLS(KrylovJL_GMRES())
        )
        @test sol.v ≈ vref rtol = 1.0e-6
        @test sol.σ ≈ σref rtol = 1.0e-6
    end

    @testset "BEC+k corrects a nearly singular J" begin
        # Block elimination loses accuracy as J approaches singular, which is exactly
        # where continuation spends its time. The correction sweeps should recover it.
        rng = StableRNG(563)
        n = 30
        U, _ = qr(rand(rng, n, n))
        svals = vcat(1.0e-11, range(1.0, 2.0; length = n - 1))
        J = Matrix(U) * Diagonal(svals) * Matrix(U)'
        b = rand(rng, n); c = rand(rng, n); d = 1.0
        f = rand(rng, n); g = 0.4
        vref, σref = reference(J, b, c, d, f, g)

        plain = solve(BorderedLinearProblem(J, b, c, d, f, g), BorderingBLS(k = 0))
        corrected = solve(BorderedLinearProblem(J, b, c, d, f, g), BorderingBLS(k = 3))

        err(s) = norm(s.v - vref) / norm(vref) + abs(s.σ - σref) / abs(σref)
        println("  nearly singular: k=0 err=", err(plain), "  k=3 err=", err(corrected))
        @test err(corrected) <= err(plain)
    end

    @testset "a wide border" begin
        rng = StableRNG(564)
        n, m = 8, 2
        J = rand(rng, n, n) + n * I
        # A wide border is a tuple of states. It is not inferred from an array's
        # shape, because a state can itself be a matrix.
        bt = ntuple(_ -> rand(rng, n), m)
        ct = ntuple(_ -> rand(rng, n), m)
        d = [1.2 0.3; 0.4 1.5]
        f = rand(rng, n); g = [0.6, 0.8]
        M = [reduce(hcat, collect(bt)); ]
        M = [J reduce(hcat, collect(bt)); reduce(hcat, collect(ct))' d]
        xref = M \ vcat(f, g)
        prob = BorderedLinearProblem(J, bt, ct, d, f, g)

        # DirectBLS assembles the whole thing, so a wide border is no different.
        sol = solve(prob, DirectBLS())
        @test sol.v ≈ xref[1:n] rtol = 1.0e-9
        @test sol.σ ≈ xref[(n + 1):end] rtol = 1.0e-9

        # Bordering handles it too: m inner solves for the border block, then a
        # small m x m solve. Checked against the same assembled reference.
        solb = solve(prob, BorderingBLS())
        @test successful_retcode(solb)
        @test solb.v ≈ xref[1:n] rtol = 1.0e-9
        @test solb.σ ≈ xref[(n + 1):end] rtol = 1.0e-9

        # And the correction sweeps work for a wide border as well.
        solk = solve(prob, BorderingBLS(k = 2))
        @test solk.v ≈ xref[1:n] rtol = 1.0e-9
        @test solk.σ ≈ xref[(n + 1):end] rtol = 1.0e-9
    end

    @testset "every inner algorithm gives the right answer" begin
        # The GPU run found LUFactorization returning a wrong answer with a Success
        # retcode, which this suite could not have caught: the only test using an
        # explicit inner algorithm checked cache state, never correctness.
        rng = StableRNG(565)
        n = 40
        J = rand(rng, n, n) + n * I
        b = rand(rng, n); c = rand(rng, n); d = 1.7; f = rand(rng, n); g = 0.35
        vref, σref = reference(J, b, c, d, f, g)

        for (name, inner) in (
                ("default", nothing),
                ("LUFactorization", LUFactorization()),
                ("KrylovJL_GMRES", KrylovJL_GMRES()),
            )
            for k in (0, 2)
                sol = solve(
                    BorderedLinearProblem(J, b, c, d, f, g),
                    BorderingBLS(inner = inner, k = k)
                )
                @test successful_retcode(sol)
                @test sol.v ≈ vref rtol = 1.0e-6
                @test sol.σ ≈ σref rtol = 1.0e-6
            end
        end
    end

    @testset "the caller's arrays are not mutated" begin
        # A solve that overwrites `b` in place would destroy the problem the user
        # handed us, and corrupt the BEC+k residual, which re-reads it.
        rng = StableRNG(566)
        n = 30
        J = rand(rng, n, n) + n * I
        b = rand(rng, n); c = rand(rng, n); d = 1.0; f = rand(rng, n); g = 0.5
        J0, b0, c0, f0 = copy(J), copy(b), copy(c), copy(f)

        for inner in (nothing, LUFactorization(), KrylovJL_GMRES())
            solve(BorderedLinearProblem(J, b, c, d, f, g), BorderingBLS(inner = inner, k = 2))
            @test b == b0
            @test f == f0
            @test c == c0
            @test J == J0
        end
    end

    @testset "a state that is not a vector" begin
        # A 2D problem keeps its state as a matrix. Requiring a vector would push
        # `vec`/`reshape` onto the caller, so the state shape is preserved end to end
        # and only the inner solve sees a flattened form.
        N = 4
        a = 3.0
        f2 = [0.9 0.4 0.2 0.6; 0.3 0.8 0.1 0.4; 0.5 0.1 0.7 0.2; 0.6 0.5 0.4 0.8]
        b2 = [0.3 0.1 0.2 0.4; 0.4 0.2 0.5 0.7; 0.8 0.6 0.3 0.2; 0.1 0.3 0.4 0.6]
        c2 = [0.2 0.6 0.4 0.5; 0.7 0.1 0.3 0.2; 0.5 0.4 0.1 0.3; 0.3 0.2 0.8 0.1]
        d2 = 1.7; g2 = 0.3

        apply(v, u, p, t) = a .* v
        apply(w, v, u, p, t) = (w .= a .* v; w)
        J2 = FunctionOperator(apply, zeros(N, N), zeros(N, N); islinear = true)

        prob2 = BorderedLinearProblem(J2, b2, c2, d2, f2, g2)
        sol2 = solve(prob2, BorderingBLS(KrylovJL_GMRES()))

        @test successful_retcode(sol2)
        # The state comes back in its own shape, not flattened.
        @test size(sol2.v) == size(f2)
        @test sol2.σ isa Number

        nn = N * N
        M2 = [a * Matrix(I, nn, nn) vec(b2); vec(c2)' fill(d2, 1, 1)]
        xref2 = M2 \ vcat(vec(f2), g2)
        @test vec(sol2.v) ≈ xref2[1:nn] rtol = 1.0e-8
        @test sol2.σ ≈ xref2[end] rtol = 1.0e-8
    end

    @testset "shape errors are caught" begin
        n = 5
        J = zeros(n, n)
        # `J` is only applied and solved against, so it is deliberately not checked:
        # it may be matrix-free. The border is checked against the state instead.
        @test_throws DimensionMismatch BorderedLinearProblem(
            J, zeros(n + 1), zeros(n), 1.0, zeros(n), 1.0
        )
        @test_throws DimensionMismatch BorderedLinearProblem(
            J, zeros(n), zeros(n), 1.0, zeros(n + 1), 1.0
        )
    end
end
