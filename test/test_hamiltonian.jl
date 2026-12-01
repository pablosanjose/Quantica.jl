using Quantica: Hamiltonian, ParametricHamiltonian, BarebonesOperator, OrbitalSliceMatrix, SparseMatrixCSC,
      sites, nsites, nonsites, nhoppings, coordination, flat, hybrid, transform!, nnz, nonzeros, dcell, harmonics,
      parent_hamiltonian, call!, Serializer, AppliedSerializer, σ
using Quantica.SparseArrays: sparse

@testset "basic hamiltonians" begin
    presets = (LatticePresets.linear, LatticePresets.square, LatticePresets.triangular, LatticePresets.honeycomb,
               LatticePresets.cubic, LatticePresets.fcc, LatticePresets.bcc, LatticePresets.hcp)
    types = (Float16, Float32, Float64)
    ts = (1, 2.0I, @SMatrix[1 2; 3 4], 1.0f0*I)
    orbs = (1, Val(1), Val(2), 2)
    # all presets × supercell × orbital variants, with the float type cycled through (see testutils.jl)
    for (preset, sc, (t, o), type) in cyclic_product((presets, (false, true), tuple.(ts, orbs)), (types,))
        lat = sc ? supercell(preset(; type)) : preset(; type)
        dn0 = ntuple(_ -> 1, Val(Quantica.latdim(lat)))
        @test hamiltonian(lat, onsite(t) + hopping(t; range = 1), orbitals = o) isa Hamiltonian
        @test hamiltonian(lat, onsite(t) - hopping(t; dcells = dn0), orbitals = o) isa Hamiltonian
    end
    h = LatticePresets.honeycomb() |> hopping(1, range = 1/√3)
    @test h[SA[0,0]] === h[()] === flat(h.harmonics[1].h)
    # Inf range
    h = LatticePresets.square() |> supercell(region = RegionPresets.rectangle((5,6))) |>
        hamiltonian(hopping(1, range = Inf))
    @test Quantica.nhoppings(h) == 1190
    h = LatticePresets.square() |> hamiltonian(hopping(1, dcells = (10,0), range = Inf)) |> transform(r -> SA[0 1; 2 0] * r)
    @test Quantica.nhoppings(h) == 1
    @test isassigned(h, (10,0))
    @test bravais_matrix(h) == SA[0 1; 2 0]
    h = LatticePresets.honeycomb() |> hamiltonian(onsite(1.0, sublats = :A) + hopping(I, range = 2/√3), orbitals = (Val(1), Val(2)))
    @test Quantica.nonsites(h) == 1
    @test Quantica.nhoppings(h) == 24
    @test ishermitian(h)
    h = LatticePresets.square() |> supercell(3) |> hamiltonian(hopping(1, range = 3) |> plusadjoint)
    @test Quantica.nhoppings(h) == 252
    @test ishermitian(h)
    h = LatticePresets.honeycomb() |> hamiltonian(hopping(1, range = (1, 1)))
    @test Quantica.nhoppings(h) == 12
    h = LatticePresets.honeycomb() |> hamiltonian(hopping(1, range = (1, 2), sublats = :A => :B))
    @test Quantica.nhoppings(h) == 9
    @test !ishermitian(h)
    h = LatticePresets.honeycomb() |> hamiltonian(hopping(1, range = (1, 2), sublats = :A => :B) |> plusadjoint)
    @test Quantica.nhoppings(h) == 18
    @test ishermitian(h)
    h = LatticePresets.honeycomb() |> hamiltonian(hopping(1, range = (1, 2/√3)))
    @test Quantica.nhoppings(h) == 18
    h = LatticePresets.honeycomb() |> hamiltonian(hopping(1, range = (2, 1)))
    @test Quantica.Quantica.nhoppings(h) == 0
    h = LatticePresets.honeycomb() |> hamiltonian(hopping(1, range = (30, 30)))
    @test Quantica.Quantica.nhoppings(h) == 12
    h = LatticePresets.honeycomb() |> hamiltonian(hopping(1, range = (10, 10.1)))
    @test Quantica.Quantica.nhoppings(h) == 48
    @test Hamiltonian{3}(h) isa Hamiltonian{<:Any,3}
    @test convert(Hamiltonian{3}, h) isa Hamiltonian{<:Any,3}
    h = LP.honeycomb() |> hamiltonian(@hopping((; t=1) -> t*SA[1 0], sublats = :B => :A) |> plusadjoint, orbitals = (1,2))
    @test ishermitian(h())
end

@testset "hamiltonian hermiticity and harmonic order" begin
    # tolerance is global, not per harmonic: rounding-level noise next to O(1) terms is fine
    h = LP.linear() |> onsite(1) + hopping((r, dr) -> dr[1] > 0 ? 1e-18 : 0.0)
    @test ishermitian(h)
    # a stored, all-zero harmonic without a -dn partner
    h = LP.linear() |> onsite(1) + hopping(0, dcells = (1,))
    @test ishermitian(h)
    @test !ishermitian(LP.linear() |> onsite(1) + hopping(1, dcells = (1,)))
    # same tolerance as the eigensolver's check on Bloch matrices
    h = LP.linear() |> hopping((r, dr) -> dr[1] > 0 ? 1.0 : 1.0 + 1e-10)
    @test !ishermitian(h) && !Quantica.ishermitian_approx(Matrix(h(0.3)))
    @test ishermitian(h; rtol = 1e-8)
    # multiorbital, 2D, with intercell hoppings
    h = LP.honeycomb() |> hamiltonian(onsite(SA[1 im; -im 2], sublats = :B) +
        hopping(SA[0 1; 1 0], range = 1) + hopping(SA[1 1; 1 1]), orbitals = 2)
    @test ishermitian(h) && ishermitian(reverse(h))
    @test allocs(ishermitian, h) == 0
    # Each path of ishermitian, with Hamiltonians built from given harmonics (dn = 0, and
    # optionally a (1, -1) pair). sp(...) keeps explicit zeros as stored entries
    h0 = LP.linear() |> supercell(3) |> hopping(1)
    bs, b = Quantica.blockstructure(h0), Quantica.bloch(h0)
    sp(I, J, V) = sparse(I, J, ComplexF64.(V), 3, 3)
    har(dn, A) = Quantica.Harmonic(SA[dn], Quantica.HybridSparseMatrix(bs, A))
    herm(A0) = ishermitian(Hamiltonian(lattice(h0), bs, [har(0, A0)], b))
    herm(A0, A1, A1´) = ishermitian(Hamiltonian(lattice(h0), bs, [har(0, A0), har(1, A1), har(-1, A1´)], b))
    # dn = 0: real diagonal, matched (1,2)/(2,1), and zero (3,1) and (2,3) without partners
    @test herm(sp(SA[1, 1, 2, 3, 2], SA[1, 2, 1, 1, 3], SA[2, 1+im, 1-im, 0, 0]))
    @test !herm(sp(SA[1], SA[1], SA[im]))          # imaginary diagonal
    @test !herm(sp(SA[2], SA[3], SA[1]))           # upper entry without partner
    @test !herm(sp(SA[3], SA[1], SA[1]))           # lower entry without partner
    # (1, -1) pair: matched A1[1,2]/A1´[2,1], and zero A1[3,3] and A1´[1,1] without partners
    Z = sp(SA[1], SA[1], SA[0])
    @test herm(Z, sp(SA[1, 3], SA[2, 3], SA[2, 0]), sp(SA[2, 1], SA[1, 1], SA[2, 0]))
    @test !herm(Z, sp(SA[1, 3], SA[2, 3], SA[2, 0]), sp(SA[2, 1], SA[1, 1], SA[2, 1]))
    # duplicate dn are rejected, also if not adjacent after sorting, e.g. [1], [-1], [1]
    h = LP.linear() |> hopping(1)
    hars = harmonics(h)
    @test_throws ArgumentError Hamiltonian(lattice(h), Quantica.blockstructure(h), [hars; hars[2]], Quantica.bloch(h))
    # the order of harmonics is frozen after construction
    h = LP.linear() |> hopping(1)
    @test_throws Base.CanonicalIndexError sort!(harmonics(h))
    @test_throws MethodError push!(harmonics(h), harmonics(h)[2])
    # reverse swaps the order within (dn, -dn) pairs. Copies must not re-sort them, since
    # modifiers point to harmonics by index. Pairs stay adjacent, so that Bloch matrices
    # remain bitwise Hermitian (#422)
    h = LP.linear() |> supercell(2) |> hopping(1) + @hopping((r, dr; t = 0) -> im * t * dr[1]) +
        @onsite((r; o = 0) -> o * r[1])
    hr = reverse(h)
    m = hr(0.3; t = 0.7, o = 0.2)
    @test m ≈ h(-0.3; t = 0.7, o = 0.2)
    @test m == m'
    for f in (copy, Quantica.minimal_callsafe_copy)
        m´ = f(hr)(0.3; t = 0.7, o = 0.2)
        @test m´ ≈ m && m´ == m´'
    end
end

@testset "hamiltonian aliasing" begin
    # lattice aliasing in ParametricHamiltonian
    h = LP.linear() |> @hopping((; t = 1) -> t)
    h´ = Quantica.copy_lattice(h)
    @test lattice(hamiltonian(h´)) === lattice(parent(h´))
        # without the above guarantee (#387), this would fail
        # begin
        #     h2 = LP.square() |> hopping(1)
        #     h = @stitch(h2, SA[2], k)
        #     g1 = greenfunction(h, GS.Schur(; boundary = 0))
        #     oh = h |> attach(g1, cells = SA[0], reverse = true)
        #     @test bravais_matrix(lattice(h)) == SA[1 0]'
        # end
    h = @stitch(HP.graphene(), SA[1], ϕ)
    h´ = Quantica.minimal_callsafe_copy(h)
    @test h´.modifiers[1].ph !== h.modifiers[1].ph
end

@testset "hamiltonian orbitals" begin
    lat = LP.honeycomb()
    hop = hopping(SA[1 0], sublats = :A => :B)
    h = hamiltonian(lat, plusadjoint(hopping(hop)) + onsite(1, sublats = 2), orbitals = (2, Val(1)))
    h´ = hamiltonian(lat, hop + hop' + onsite(1, sublats = 2), orbitals = (2, Val(1)))
    @test h isa Hamiltonian
    @test h == h´
    @test_throws ArgumentError hamiltonian(lat, hopping(SA[1 0]), orbitals = (2, Val(1)))
    h = hamiltonian(lat, hopping(I) + onsite(SA[1 0; 0 1], sublats = :A), orbitals = (2, Val(1)))
    @test h isa Hamiltonian
end

@testset "hamiltonian sublats" begin
    lat = LP.honeycomb()
    h = hamiltonian(lat, hopping(1, sublats = (:A,:B) .=> (:A, :B)))
    @test iszero(h((1,2)))
    h = hamiltonian(lat, hopping(1, sublats = :A => :B))
    @test h((0,0)) == SA[0 0; 3 0]
    h = hamiltonian(lat, hopping(1, sublats = :A => :B) |> plusadjoint)
    @test h((0,0)) == SA[0 3; 3 0]
    h = hamiltonian(lat, hopping(1, sublats = (:A,:B) .=> (:B, :A), range = neighbors(2)))
    @test h((0,0)) == SA[0 3; 3 0]
    h = hamiltonian(lat, hopping(1, sublats = (:A,:B) => (:A, :B), range = neighbors(2)))
    @test h((0,0)) == SA[6 3; 3 6]
    h = hamiltonian(lat, hopping(1, sublats = (:A => :B, :A => :A), range = neighbors(2)))
    @test h((0,0)) == SA[6 0; 3 0]
    h = hamiltonian(lat, hopping(1, sublats = (:A => :B, (:A, :B) .=> (:A, :B)), range = neighbors(2)))
    @test h((0,0)) == SA[6 0; 3 6]
end

@testset "hamiltonian presets" begin
    h = HP.graphene(; a0 = 1, dim = 3, range = neighbors(2), t0 = 2.7, β = 3, orbitals = 2, names = (:a, :b), type = Float32)
    @test h isa Hamiltonian{Float32,3,2}
    h = HP.twisted_bilayer_graphene(; twistindex = 0, rangeinterlayer = 2, interlayerdistance = 1, a0 = 1, hopintra = 2.7 * I, orbitals = 2, names = (:A, :B, :A´, :B´))
    @test h isa Hamiltonian{Float64,3,2}
end

@testset "siteselectors/hopselectors" begin
    lat = LatticePresets.linear()
    @test supercell(lat, region = RP.segment(10)) isa Quantica.Lattice
    lat = LatticePresets.bcc()
    for r in (RP.sphere(3), RP.cube(3), RP.spheroid((3,4,5), (3,3,3)), RP.cuboid((3,4,5), (2,3,4)))
        @test supercell(lat, region = r) isa Quantica.Lattice
    end
    lat = LatticePresets.honeycomb()
    for r in (RP.circle(10), missing), s in (:A, 1, (:A, :B), [1, :B], missing), c in (SA[0,1], (0,1)), cs in (c, (c, 2 .* c), [c, 2 .* c], missing)
        @test supercell(lat, region = r, sublats = s, cells = cs) isa Quantica.Lattice
    end
    r1 = RP.ellipse((10,15))
    r2 = (r, dr) -> norm(r) + norm(dr) < 2
    for region in (r1, missing), sublats in (:A, 1, (:A, :B), missing)
        @test Quantica.apply(siteselector(; region, sublats), lat) isa Quantica.AppliedSiteSelector
    end
    # HopSelector fields are sanitized independently, except region × dcells (see apply in
    # src/apply.jl), so we take all combinations of those (and sublats) and cycle the rest
    sublatss  = (:A, 1, (:A, :B), missing)
    dcellss   = (SA[0,1], (SA[0,1], SA[0,2]), (0,1), ((0,1), (0,2)), missing)
    regions   = (r2, missing)
    ranges    = (1, neighbors(2), (1, 2.0), (1, neighbors(3)))
    sublats´s = (:A, 1, (:A, :B))
    for (sublats, dcells, regionhop, range, sublats´) in cyclic_product((sublatss, dcellss, regions), (ranges, sublats´s))
        sublatshop = ifelse(sublats === missing, missing, sublats´ .=> sublats)
        @test Quantica.apply(hopselector(; range, dcells, region = regionhop, sublats = sublatshop), lat) isa Quantica.AppliedHopSelector
        sublatshop = ifelse(sublats === missing, missing, sublats´ => sublats)
        @test Quantica.apply(hopselector(; range, dcells, region = regionhop, sublats = sublatshop), lat) isa Quantica.AppliedHopSelector
    end
    # Unmatched sublattice (Issue #361)
    @test (LP.linear(; names = :C) |> onsite(1; sublats = :A)) isa Hamiltonian
    # cell selector function with constraint
    @test (LP.linear() |> supercell(2) |> hopping(1; range = 1)) |> nhoppings == 4
    @test (LP.linear() |> supercell(2) |> hopping(1; range = 1, dcells = !iszero)) |> nhoppings == 2
    @test LP.linear()[ region = RP.circle(1)] |> nsites == 3
    @test LP.linear()[cells = !iszero, region = RP.circle(1)] |> nsites == 2
    h = LP.linear() |> hopping(1; range = 2, dcells = !iszero) |> @hopping!(t->2t; dcells = [[2],[-2]])
    @test only(h()[1]) == only(h()[-1]) == 1 && only(h()[2]) == only(h()[-2]) == 2
    # Repeated sublattice names (Issue #398)
    h = lattice(sublat(0, name = :A), sublat(1, name = :B), sublat(2, name = :A), bravais = SA[3]) |>
        hopping(I, sublats = :A => :A) - onsite(2, sublats = :A) + onsite(2, sublats = :B)
    @test h(SA[0]) == SA[-2 0 1; 0 2 0; 1 0 -2]
end

@testset "models" begin
    mo = (onsite(1), onsite(r-> r[1]), @onsite((; o) -> o), @onsite((r; o=2) -> r[1]*o),
         @onsite((s; o, p) --> pos(s)[1]*o))
    mh = (hopping(1), hopping((r, dr)-> im*dr[1]), @hopping((; t) -> t), @hopping((r, dr; t) -> r[1]*t),
        @hopping((si, sj) --> im*ind(si)), @hopping((si, sj; t, p = 2) --> pos(sj)[1]*t))
    argso, argsh = (0, 1, 0, 1, 1), (0, 2, 0, 2, 2, 2)
    for (o, no) in zip(mo, argso)
        @test Quantica.narguments(only(Quantica.terms(o))) == no
    end
    for (h, nh) in zip(mh, argsh)
        @test Quantica.narguments(only(Quantica.terms(h))) == nh
    end
    for o in mo, h in mh
        @test length(Quantica.allterms(-o - 2*h)) == 2
        @test Quantica.ParametricModel(o+h) isa Quantica.ParametricModel
        m = onsite(o + h; cells = 1)
        ts = Quantica.allterms(m)
        @test length(ts) == 1 && all(t->Quantica.selector(t).cells == 1, ts)
        m = hopping(2*(o' + h'); dcells = 1)
        ts = Quantica.allterms(m)
        @test length(ts) == 1 && all(t->Quantica.selector(t).dcells == 1, ts)
    end

    # malformed models
    h = LP.linear() |> @onsite((r, dr) -> 0)
    @test_throws ArgumentError h()
    h = LP.linear() |> @hopping((r) -> 0)
    @test_throws ArgumentError h()
    h = LP.linear() |> onsite(0) |> @onsite!((; o=0) -> o)
    @test_throws ArgumentError h()
    h = LP.linear() |> onsite(0) |> @onsite!((o, r, dr; p=0) -> o)
    @test_throws ArgumentError h()
    h = LP.linear() |> hopping(0) |> @hopping!((; p=0) -> p)
    @test_throws ArgumentError h()
    h = LP.linear() |> hopping(0) |> @hopping!((o, dr; p=0) -> o)
    @test_throws ArgumentError h()

    # out of bounds indexing
    h = LP.linear() |>  @hopping((i,j; phi = zerofield) --> phi[i, j]);
    ϕ = h[cells = 0]
    @test h(phi = ϕ) isa Hamiltonian

    # catch unbounded modifiers
    h = LP.honeycomb() |> hopping(1)
    @test_nowarn h |> @hopping!(t->2t; range = Inf)
    @test_nowarn h |> @hopping!(t->2t; dcells = Returns(true))
    @test_nowarn h |> @hopping!(t->2t; region = Returns(true))
    @test_nowarn h |> @onsite!(o->2o; region = Returns(true))
    @test_nowarn h |> @onsite!(o->2o; cells = Returns(true))
end

@testset "hamiltonian supercell" begin
    h = LatticePresets.honeycomb() |> hamiltonian(hopping(1)) |> supercell((1,-1), region = r -> abs(r[2])<2)
    @test nhoppings(h) == 22
    h = LatticePresets.square() |> hamiltonian(hopping(1)) |> supercell(3) |> supercell((1,0))
    @test nsites(h) == 9
    h = LatticePresets.square() |> hamiltonian(hopping(1, range = √2)) |> supercell(5) |> supercell((1,0))
    @test nhoppings(h) == 170
    @test nsites(h) == 25
    # dim-preserving supercell reshaping should always preserve coordination
    lat = lattice(sublat((0.0, -0.1), (0,0), (0,1/√3), (0.0,1.6/√3)), bravais = SA[cos(pi/3) sin(pi/3); -cos(pi/3) sin(pi/3)]')
    h = lat |> hamiltonian(hopping(1, range = 1/√3))
    c = coordination(h)
    iter = CartesianIndices((-3:3, -3:3))
    for Ic´ in iter, Ic in iter
        sc = SMatrix{2,2,Int}(Tuple(Ic)..., Tuple(Ic´)...)
        iszero(det(sc)) && continue
        h´ = supercell(h, sc)
        h´´ = supercell(h´, 2)
        @test coordination(h´´) ≈ coordination(h´) ≈ c
        h´ = supercell(h´, Tuple(Ic))
        h´´ = supercell(h´, 2)
        @test coordination(h´´) ≈ coordination(h´)
    end
    h = LP.honeycomb() |> hamiltonian(hopping(1)) |> supercell(2) |> supercell(mincoordination = 2)
    @test nsites(h) == 6
    @test Quantica.offsets(lattice(h)) == [0, 3, 6]
    h = LP.cubic() |> hamiltonian(hopping(1)) |> supercell(4) |> supercell(mincoordination = 4)
    @test nsites(h) == 0
    h = LP.honeycomb() |> hamiltonian(hopping(1)) |> supercell(region = RP.circle(5) & !RP.circle(2)) |> supercell(mincoordination = 2)
    @test nsites(h) == 144
    h = LP.honeycomb() |> hamiltonian(hopping(1)) |> supercell(10, region = !RP.circle(2, (0,8)))
    h´ = h |> supercell(1, mincoordination = 2)
    @test nsites(h´) == nsites(h) - 1
    h = LP.square() |> hamiltonian(hopping(0)) |> supercell(4, mincoordination = 2)
    @test nsites(h) == 0
    # check dn=0 invariant
    h = LP.linear() |> hamiltonian(hopping(1)) |> supercell((1,))
    @test length(h.harmonics) == 3 && iszero(first(h.harmonics).dn)
    # seeds
    p1 = SA[100,0]
    p2 = SA[0,20]
    lat = LatticePresets.honeycomb()
    model = hopping(1, range = 1/√3) + onsite(2)
    h1 = lat |> model |> supercell(region = r -> norm(r-p1)<3, seed = p1)
    h2 = lat |> model |> supercell(region = r -> norm(r-p2)<3, seed = p2)
    h = combine(h1, h2)
    h3 = lat |> model |> supercell(region = r -> norm(r-p1)<3 || norm(r-p2)<3, seed = p2)
    @test Quantica.nsites(h) == 130
    @test Quantica.nsites(h3) == 64
end

@testset "hamiltonian stitch" begin
    for o in (1, (2,3))
        h = LatticePresets.honeycomb() |> hamiltonian(hopping((r, dr) -> 1/norm(dr) * I, range = 10), orbitals = o)
        @test_throws ArgumentError stitch(h, (1,2,3))
        @test_throws MethodError stitch(h, 1)
        wh = h |> stitch((1,2))
        @test wh(()) ≈ h(SA[1,2])
        wh = stitch(h, (1,:))
        @test wh(SA[2]) ≈ h(SA[1,2])
        h = LatticePresets.honeycomb() |> hamiltonian(hopping((r, dr) -> 1/norm(dr) * I, range = 10)) |> supercell(3)
        wh = stitch(h, (1,2))
        @test wh(()) ≈ h(SA[1,2])
        wh = stitch(h, (1,:))
        @test wh(SA[2]) ≈ h(SA[1,2])
        wh = stitch(h, (:,:))
        @test wh == h
        @test wh !== h
    end
    # Two modified hoppings wrapped into one
    h = LP.linear() |> supercell(2) |> hopping(1) |> @hopping!((t, r, dr) -> t*(r[1]-1/2))
    h´ = stitch(h, (0.2,))
    @test h(SA[0.2]) ≈ h´(SA[])
    @test !(h(SA[0.3]) ≈ h´(SA[]))
    h = LP.square() |> supercell(3, 2) |> hamiltonian(hopping(SA[0 1; 1 0], range = √2), orbitals = 2)
    h´ = @stitch(h, SA[2], ϕ)
    @test h´(SA[0.1]) ≈ h(SA[0.1,0])
    @test h´(SA[0.1], ϕ=0.3) ≈ h(SA[0.1,0.3])
    @test !(h´(SA[0.1], ϕ=0.2) ≈ h(SA[0.1,0.3]))

    # A modified and a non-modified hopping have been wrapped into one
    h = LP.square() |> supercell(2, 2) |> hopping(1)
    h´ = @stitch(h, SA[2], ϕ)
    @test h´(SA[0.1]) ≈ h(SA[0.1,0])
    @test h´(SA[0.1], ϕ=0.3) ≈ h(SA[0.1,0.3])

    # No collision
    h = LP.square() |> supercell(3, 3) |> hopping(1, range = √2)
    h´ = @stitch(h, SA[2], ϕ)
    @test h´(SA[0.1]) ≈ h(SA[0.1,0])
    @test h´(SA[0.1], ϕ=0.3) ≈ h(SA[0.1,0.3])

    # multiple axes
    h = LP.cubic() |> supercell(2) |> hopping(1, range = √2)
    h´ = @stitch(h, SA[1,3], ϕ)
    h´´ = stitch(h, (0.2, :, :))
    h´´´ = h´ |> @hopping!((t; d = 0.5) -> t * d)
    @test h(SA[0.2,0.3,0.4]) ≈ h´(SA[0.3]; ϕ = SA[0.2,0.4]) ≈ h´´(SA[0.3,0.4]) ≈ h´´´(SA[0.3]; ϕ = SA[0.2,0.4], d = 1)
    @test !(h(SA[0.2,0.3,0.4]) ≈ h´´´(SA[0.3]; ϕ = SA[0.2,0.4]))

    # stitched harmonics with equal |dn| but in a different order than in the parent
    lat = lattice(sublat((0,0,0), name = :A), sublat((0.1,0.2,0.3), name = :B); bravais = SA[1 0 0; 0 1 0; 0 0 1])
    h = lat |> onsite(1) + hopping(1, dcells = [SA[0,1,0], SA[0,-1,0]], range = 3) +
        hopping(2, dcells = [SA[1,0,1], SA[-1,0,-1]], sublats = :A => :A, range = 3) |>
        @hopping!((t; s = 1) -> s * t)
    h´ = stitch(h, (0.3, :, :))
    m = copy(h´(SA[0.2, 0.1]; s = 2))
    h´(SA[0.2, 0.1]; s = 5)
    @test h´(SA[0.2, 0.1]; s = 2) == m ≈ h(SA[0.3, 0.2, 0.1]; s = 2)
    # stitched harmonic with more stored entries than any of its parent harmonics
    h = LP.square() |> supercell(1, 8) |> onsite(1) +
        hopping(1, range = 5, region = (r, dr) -> dr[2] ≈ dr[1]) |> @hopping!((t; s = 1) -> s * t)
    h´ = stitch(h, (0.3, :))
    m = copy(h´(SA[0.2]; s = 2))
    h´(SA[0.2]; s = 5)
    @test h´(SA[0.2]; s = 2) == m ≈ h(SA[0.3, 0.2]; s = 2)

    # sync state bug #389
    h = @stitch(LP.honeycomb() |> hamiltonian(@onsite((; µ = 0.0) -> -µ*σ.z), orbitals=2), SA[1], ϕ) |> @onsite!((o; v=1) -> o + v*σ.z);
    @test h(SA[0]; v = 5) == Quantica.Diagonal([5, -5, 5, -5])

    # no supercell of stitch allowed (Issue #388)
    @test_throws ArgumentError stitch(LP.honeycomb() |> @hopping((;t)->t), SA[2]) |> supercell(2)
end

@testset "hamiltonian HybridSparseMatrix" begin
    for o in (1, 2, (2, 2), (2,3))
        h = HP.graphene(orbitals = o) |> supercell(2)
        @test h[()] === h[(0,0)]
        s = h[hybrid((1,0))]
        @test !Quantica.needs_unflat_sync(s)
        if o == 1
            @test eltype(h[hybrid()]) === ComplexF64
            @test !Quantica.needs_flat_sync(s)
            @test Quantica.isaliased(s)
            @test h[()] === h[unflat()]
        elseif o == (2,2) || o == 2
            @test eltype(h[unflat()]) <: Quantica.SMatrix
            @test Quantica.needs_flat_sync(s)
            @test !Quantica.isaliased(s)
            h[()]
            @test Quantica.needs_flat_sync(s)
        else
            @test eltype(h[unflat()]) <: Quantica.SMatrixView
            @test Quantica.needs_flat_sync(s)
            @test !Quantica.isaliased(s)
            h[()]
            @test Quantica.needs_flat_sync(s)
        end
        @test_throws BoundsError h[(1,1)]
        bs = Quantica.blockstructure(h)
        hflat, hunflat = h[()], h[unflat()]
        @test Quantica.flat(Quantica.HybridSparseMatrix(bs, hflat)) == hflat
        @test unflat(Quantica.HybridSparseMatrix(bs, hunflat)) == hunflat
        @test Quantica.flat(Quantica.HybridSparseMatrix(bs, hunflat)) == hflat
        @test unflat(Quantica.HybridSparseMatrix(bs, hflat)) == hunflat
        # Tampering protection
        h[(1,0)][1,1] = 1
        @test_throws ArgumentError h[(1,0)]
        @test h[unflat(0,0)] isa Quantica.SparseMatrixCSC
        @test_throws ArgumentError h((0,0))
    end
end

@testset "hamiltonian call" begin
    for o in (1, (2,3))
        h = HP.graphene(orbitals = o) |> supercell(2)
        @test h() == h
        @test h() !== h
        @test h(; param = 1) == h
        @test_throws ArgumentError h(())
        @test_throws ArgumentError h(1,2)
        @test h((1,2)) == h(SA[1,2])
        @test Quantica.call!(h, (1,2)) === Quantica.call!(h, SA[2,3]) === Quantica.call!_output(h)
        h = supercell(h)
        @test h(()) == h(SA[]) == h[()]
        @test Quantica.call!(h, ()) === Quantica.call!(h, SA[]) === h[()] === Quantica.call!_output(h)
    end
    h = hamiltonian(LP.linear(), hopping(1))
    @test h(π) == h((π,)) == h([π]) == [-2;;]
    # (dn, -dn) harmonics are summed in pairs, so Bloch matrices are bitwise Hermitian
    for h in (LP.square() |> hopping(1, range = 2), HP.graphene(orbitals = 2))
        @test ishermitian(h((0.3, 1.1))) && ishermitian(h((0.3, 1.1), 1))
    end
    # dr is exactly antisymmetric, so dr-dependent hoppings give exactly adjoint harmonics
    h = LP.honeycomb() |> hamiltonian(hopping((r, dr) -> SA[1 im; -im 2] / norm(dr), range = 3), orbitals = 2)
    @test all(har -> h[dcell(har)] == h[-dcell(har)]', harmonics(h))
    @test ishermitian(h((0.3, 1.1))) && ishermitian(h((0.3, 1.1), 1))
    # harmonics must have unique dn
    har = last(harmonics(h))
    @test_throws ArgumentError Hamiltonian(Quantica.lattice(h), Quantica.blockstructure(h), [har, har])
end

@testset "parametric hamiltonian" begin
    lat = LP.honeycomb() |> supercell(2)
    h = hamiltonian(lat, @onsite((; o) -> o))
    h0 = h((0,0); o = 2)
    @test h0 == 2I
    @test Quantica.nnz(h0) == 8
    @test_throws UndefKeywordError h((0,0))
    h = hamiltonian(lat, @onsite((r; o = 0) -> o*r[1]))
    @test h((0,0); o = 2) ≈ Quantica.Diagonal([0, -1, 1, 0, 0, -1, 1, 0])
    @test h(; o = 1)[()] !== h(; o = 2)[()]
    @test Quantica.call!(h; o = 1)[()] === Quantica.call!(h; o = 2)[()]
    h´ = hamiltonian(h, @onsite!((o´, r; o = 0) -> o´ - o*r[1]))
    @test iszero(h´((0,0), o = 3))
    @test Quantica.nnz(h´((0,0), o = 3)) == 8
    h = hamiltonian(lat, onsite(1) + @hopping((r, dr; t) -> t * cis(dr[2])),
        @hopping!((t´, r, dr; takeabs = false) -> ifelse(takeabs, abs(t´), t´)))
    @test ishermitian(h(t = 1))
    h0 = h(t = 1)((0,0))
    @test !all(x -> x isa Real, h0)
    h0 = h(t = 1, takeabs = true)((0,0))
    @test all(==(1), Quantica.nonzeros(h0))
    h = LatticePresets.linear() |> hopping(1) |> @onsite!((o; k) -> o + k*I)
    # No onsites, no need to specify k
    @test h() isa Hamiltonian
    # Issue #35
    for orb in (Val(1), Val(2))
        h = LatticePresets.triangular() |> hamiltonian(hopping(I) + onsite(I), orbitals = orb) |> supercell(10)
        h´ = hamiltonian(h, @onsite!((o, r; b) -> o+b*I), @hopping!((t, r, dr; a = 2) -> t+r[1]*I),
                       @onsite!((o, r; b) -> o-b*I), @hopping!((t, r, dr; a = 2) -> t-r[1]*I))
        @test isapprox(h´(a=1, b=2)((1, 2)), h((1, 2)))
    end
    # Issue #37
    for orb in (Val(1), Val(2))
        h = LatticePresets.triangular() |> hamiltonian(hopping(I) + onsite(I), orbitals = orb) |> supercell(10)
        h´ = hamiltonian(h, @onsite!(o -> o*cis(1)))
        @test h´()[()][1,1] ≈ h[()][1,1]*cis(1)
    end
    # Issue #54. Parametric Haldane model, unbounded modifiers
    sK(dr::SVector) = sK(atan(dr[2],dr[1]))
    sK(ϕ) = 2*mod(round(Int, 6*ϕ/(2π)), 2) - 1
    h = LatticePresets.honeycomb() |> hamiltonian(hopping(1, range = 1),
        @hopping!((t, r, dr; λ, k = SA[0,0]) ->  λ*im*sK(dr+k); sublats = :A=>:A), # These should have range = Inf
        @hopping!((t, r, dr; λ, k = SA[0,0]) -> -λ*im*sK(dr+k); sublats = :B=>:B)) # These should have range = Inf
    @test h((π/2, -π/2), λ=1) ≈ [4 1; 1 -4]
    # Non-numeric parameters
    @test h((π/2, -π/2); λ = 1, k = SA[1,0]) ≈ [-4 1; 1 4]
    # # Issue #61, type stability. TODO: must review this test
    # h = LatticePresets.honeycomb() |> hamiltonian(onsite(0))
    # @inferred hamiltonian(h, @onsite!((o;μ) -> o- μ))
    # @test_broken @inferred hamiltonian(h, @onsite!(o->2o), @hopping!((t)->2t), @onsite!((o, r)->o+r[1]))
    # @test_broken @inferred hamiltonian(h, @onsite!((o, r)->o*r[1]), @hopping!((t; p)->p*t), @onsite!((o; μ)->o-μ))

    h = LatticePresets.honeycomb() |> hamiltonian(hopping(2I), orbitals = (Val(2), Val(1)), @hopping!((t; α, β = 0) -> α * t .+ β))
    b = h((0, 0); α = 2)
    @test b == [0 0 12; 0 0 0; 12 0 0]
    @test ParametricHamiltonian{3}(h) isa ParametricHamiltonian{<:Any,3}
    # Old bug in apply
    h = LP.honeycomb() |> supercell(2) |> onsite(1) |> @onsite!(o -> 0; sublats = :A)
    @test tr(h((0,0))) == 4
    # stitch and supercell commutativity with modifier application
    h = LP.linear() |> hopping(1) |> supercell(3) |> @onsite!((o,r; E = 1)-> E*r[1]) |> @hopping!((t, r,dr; A = SA[1])->t*cis(dot(A,dr[1])))
    @test supercell(h(), 4)((1,)) ≈ supercell(h, 4)((1,))
    @test stitch(h, (2,))(()) ≈ stitch(h(), (2,))(()) ≈ h((2,))
    h = LP.linear() |> supercell(3) |> @hopping((r,dr; ϕ = 1) -> cis(ϕ * dr[1]))
    @test supercell(h(), 4)((1,)) ≈ supercell(h, 4)((1,))
    @test stitch(h(), (2,))(()) ≈ h((2,))
    h0 = LP.square() |> hopping(1) |> supercell(3) |> @hopping!((t, r, dr; A = SA[1,2]) -> t*cis(A'dr))
    h = stitch(h0, (0.2,:))
    @test h0((0.2, 0.3)) ≈ h((0.3,))
    # non-spatial models
    h = LP.linear() |> @hopping((i,j) --> ind(i) + ind(j)) + @onsite((i; k = 1) --> pos(i)[k])
    @test ishermitian(h())
    # null selectors
    h0 = LP.square() |> onsite(0) + hopping(0) |> supercell(3) |> @onsite!((t, r) -> 1; sublats = Symbol[])
    @test iszero(h0())
    h0 = LP.square() |> hopping(0) |> supercell(3) |> @hopping!((t, r, dr) -> 1; dcells = SVector{2,Int}[])
    @test iszero(h0())
    # Issue #118
    sublats = :A;
    h0 = LP.honeycomb() |>
        @hopping(r->0, sublats, range = 2) + @onsite((r; p = 3) ->3p; sublats) + @onsite((r; q = 3) ->3q, sublats, region = RP.circle(2)) |>
        @hopping!((t, r, dr; p = 1) -> p+r[2], dcells = SVector{2,Int}[]) |> @onsite!((o, r; q = 1) -> o + q, sublats, region = RP.circle(3))
    @test h0 isa ParametricHamiltonian
    @test Quantica.parameter_names(h0) == [:p, :q]

    # no allocations even for large models
    h = LP.linear() |> sum(@onsite((; a = 0) -> 0) for _ in 1:20)
    @test allocs(Quantica.call!, h; a = 0) == 0

    # forced specialization of pass-through args in parametric terms (was 252 allocations)
    hal(dr) = im * sign(cos(3 * atan(dr[2], dr[1]))) / (3√3)
    g(α, r, dr, N, a) = (l = round(Int, r[3]/a + (N + 1)/2); hal(dr) * (l == 1 ? α[1] : l == N ? α[2] : 0.0))
    mk(N, a) = @hopping((r, dr; α = nothing) -> g(α, r, dr, N, a), range = 1)
    h = LP.honeycomb(dim = 3) |> mk(1, 0.335)
    @test allocs(Quantica.call!, h, SA[0.1, 0.2]; α = (0.3, 0.4)) == 0

    # several heterogeneous modifiers, with omitted (default) params (was 3 allocations)
    h = LP.honeycomb(dim = 3) |> hamiltonian(@onsite((r; m = 0) -> m * r[3]) +
        @hopping((r, dr; t2 = 0.1) -> t2 * hal(dr); range = 1) +
        @hopping((r, dr; t3 = 0.1, ξ = 1.0) -> t3 * exp(-hypot(dr...)/ξ); range = 2),
        @hopping!((t, r, dr; λ = 1, B = 0) -> λ * t * cis(B * r[1] * dr[2]))) |> supercell(2)
    @test allocs(Quantica.call!, h, SA[0.1, 0.2]; m = 0.1, t2 = 0.2, t3 = 0.3, ξ = 1.0, λ = 1.0) == 0
end

@testset "ExternalPresets.wannier90" begin
    # wannier import
    w = EP.wannier90("wannier_test_tb.dat", htol = 1e-4, rtol = 1e-4, dim = 2, type = Float32);
    h = hamiltonian(w)
    @test h isa Hamiltonian{Float32,2,2,ComplexF32}
    R = position(w)
    @test R isa BarebonesOperator{2,SVector{2,ComplexF32}}
    @test R[sites(1)] isa SVector{2,ComplexF32}
    @test_throws Quantica.Dictionaries.IndexError R[SA[1000,0]]
    @test iszero(R[sites(1), sites(SA[1000,0],1)])

    # Wannier90 coupling to dipole moments
    w = EP.wannier90("wannier_test2_tb.dat", onsite(2); dim = 2, htol = 1e-4, rtol = 1e-4) |> @onsite!((o; k = 1) -> o * k)
    h = hamiltonian(w)
    R = position(w)
    hE = h |> @onsite!((o, i; E = SA[0,0]) --> o + E'*R[i,i]) |> @hopping!((t, i, j; E = SA[0,0]) --> t + E'*R[i,j])
    @test hE() isa Hamiltonian{Float64,2,2}
end

@testset "hamiltonian nrange" begin
    lat = LatticePresets.honeycomb(a0 = 2)
    @test Quantica.nrange(1, lat) ≈ 2/√3
    @test Quantica.nrange(2, lat) ≈ 2
    @test Quantica.nrange(3, lat) ≈ 4/√3
    @test hamiltonian(lat, hopping(1)) |> nhoppings == 6
    @test hamiltonian(lat, hopping(1, range = neighbors(2))) |> nhoppings == 18
    @test hamiltonian(lat, hopping(1, range = neighbors(3))) |> nhoppings == 24
    @test hamiltonian(lat, hopping(1, range = (neighbors(2), neighbors(3)))) |> nhoppings == 18
    @test hamiltonian(lat, hopping(1, range = (neighbors(20), neighbors(20)))) |> nhoppings == 18
    @test hamiltonian(lat, hopping(1, range = (neighbors(20), neighbors(21)))) |> nhoppings == 30
end

@testset "hamiltonians transform" begin
    h = LP.honeycomb(dim = 3) |> hamiltonian(hopping(1))
    h1 = copy(h)
    h2 = transform!(h1, r -> SA[1 2 0; 2 3 0; 0 0 1] * r + SA[0,0,1])
    h3 = h1 |> transform!(r -> SA[1 2 0; 2 3 0; 0 0 1] * r + SA[0,0,1])
    @test h1 === h2 === h3
    @test all(r->r[3] == 2.0, sites(lattice(h3)))
    @test h((1,2)) == h3((1,2))
    h = LP.square() |> @hopping((; t=1) -> t) |> supercell((2,0), (0, 1))
    h´ = h |> transform(r -> SA[r[2], r[1]])
    @test sites(lattice(h´)) == sites(h´.h.lattice) != sites(lattice(h))
    @test sites(lattice(h´)) == [SA[0,0], SA[0,1]]
    h´´ = reverse(h´)
    @test bravais_matrix(lattice(h´´)) == - bravais_matrix(lattice(h´))
    @test all(dcell(har´´) == -dcell(har´) for (har´´, har´) in zip(harmonics(h´´), harmonics(h´)))
    @test Quantica.reverse_bravais!(h´´) === h´´
    @test bravais_matrix(lattice(h´´)) == bravais_matrix(lattice(h´))
    # reverse invariants
    h = LP.square() |> supercell(2) |> hopping((r, dr) -> im*dr[2] + abs(dr[1]))
    h1 = @stitch(h, SA[1], ϕ1)
    hr = reverse(h1)
    @test h1(SA[1]) ≈ hr(SA[-1])
    @test h1(SA[1,2]'*bravais_matrix(h1)) ≈ hr(SA[1,2]'*bravais_matrix(hr))
    h2 = @stitch(h1, SA[1], ϕ2)
    @test h2(SA[], ϕ1=2, ϕ2=3) ≈ h(SA[2,3])
    h3 = @stitch(reverse(@stitch(h, SA[2], ϕ2)), SA[1], ϕ1)
    @test h3(SA[], ϕ1=2, ϕ2=3) ≈ h(SA[-2,3])
    @test !(h3(SA[], ϕ1=2, ϕ2=3) ≈ h(SA[2,3]))
    h = LP.linear() |> @hopping((r, dr) -> im*dr[1])
    @test h(SA[1]) ≈ reverse(h)(SA[-1]) != SA[0]
    h = LP.linear() |> @hopping((i,j) --> im*(cell(i)-cell(j))[1])
    @test h(SA[1]) ≈ reverse(h)(SA[1]) != SA[0]
end

@testset "hamiltonians combine" begin
    h1 = LP.square(dim = Val(3)) |> hamiltonian(hopping(1))
    h2 = transform(h1, r -> r + SA[0,0,1])
    h = combine(h1, h2; coupling = hopping((r,dr) -> exp(-norm(dr)), range = √2))
    @test Quantica.coordination(h) == 9
    h0 = LP.honeycomb(dim = Val(3), names = (:A, :B)) |> hamiltonian(hopping(1))
    ht = LP.honeycomb(dim = Val(3), names = (:At, :Bt)) |> hamiltonian(hopping(1)) |> transform!(r -> r + SA[0,1/√3,1])
    hb = LP.honeycomb(dim = Val(3), names = (:Ab, :Bb)) |> hamiltonian(hopping(1)) |> transform!(r -> r + SA[0,1/√3,-1])
    h = combine(hb, h0, ht; coupling = hopping((r,dr) -> exp(-norm(dr)), range = 2,
        sublats = ((:A,:B) => (:At, :Bt), (:A,:B) => (:Ab, :Bb))) |>  plusadjoint)
    @test iszero(h((0,0))[1:2, 5:6])
    h = combine(hb, h0, ht; coupling = hopping((r,dr) -> exp(-norm(dr)), range = 2))
    @test !iszero(h((0,0))[1:2, 5:6])
    # Non-unique names
    h1 = LP.linear(dim = 2) |> hopping(1)
    h2 = LP.linear(dim = 2) |> hamiltonian(@hopping((; p = 1) -> p*I), orbitals = 2)
    coupling = @hopping((; p = 1) -> im*p*SA[1 0], range = 3, sublats = :B => :A) |> plusadjoint
    @test combine(h1, h2) isa ParametricHamiltonian  # non-unique names are now allowed with parametric
    @test combine(h1, h2(); coupling) isa ParametricHamiltonian
    @test combine(h1, h2()) isa Hamiltonian
    h2 = LP.linear(dim = 2, names = :B) |> hamiltonian(@hopping((; p = 1) -> p*I), orbitals = 2)
    @test combine(h1, h2) isa ParametricHamiltonian{Float64,2,1,Quantica.SMatrixView{2,2,ComplexF64,4}}
    # this `combine` exercises #313, because lattice(h1) + lattice(h2) has smaller neighbor distance than lattice(h2)
    h = combine(h1, h2; coupling)
    @test h isa ParametricHamiltonian{Float64,2,1,Quantica.SMatrixView{2,2,ComplexF64,4}}
    @test ishermitian(h((p = 10)))
    @test h(0; p = 10) == SA[2 70im 0; -70im  20 0; 0 0 20]
    # block filtering
    l1 = LP.linear(dim = 2, names = :A) |> supercell(2) |> supercell
    l2 = translate(lattice(l1, names = :B), SA[0,1])
    models = hopping(I), @hopping((; a = 1.0) -> a*I)
    couplings = hopping(I), @hopping((; τ = 1.0) -> τ*I)
    for orbitals in (1, 2), model in models, coupling in couplings
        h1 = l1 |> hamiltonian(model; orbitals)
        h2 = l2 |> hamiltonian(model; orbitals)
        hc = combine(h1, h2; coupling)
        scalarcoupling = coupling isa Quantica.TightbindingModel
        scalarmodel = model isa Quantica.TightbindingModel
        if scalarcoupling && scalarmodel
            @test hc isa Hamiltonian
        else
            @test hc isa ParametricHamiltonian
        end
        h = hc(τ = 10, a = 2)[unflat()]
        one = ifelse(orbitals == 1, 1, SA[1 0; 0 1])
        @test h[1,2] == h[2,1] == h[3,4] == h[4,3] == ifelse(scalarmodel, 1, 2) * one
        @test h[1,3] == h[3,1] == h[2,4] == h[4,2] == ifelse(scalarcoupling, 1, 10) * one
    end
    # Sublats with same name (Issue #398)
    lat0 = LatticePresets.honeycomb(dim = 3)
    lat = combine(lat0, translate(lat0, SA[0,1,1]/sqrt(3)))
    @test Quantica.sublatnames(lat) == SA[:A,:B,:A,:B]
    model = hopping(I, sublats = (:A, :B) .=> (:B,:A))
    h = lat |> model
    @test h(SA[0,0]) == SA[0 3 0 0; 3 0 1 0; 0 1 0 3; 0 0 3 0]
    model = hopping(I, sublats = (:A, :B) .=> (:B,:A), range = 1)
    h1 = lat |> hamiltonian(model, orbitals = 2)
    h0 = lat0 |> hamiltonian(model, orbitals = 2)
    h1´ = combine(h0, translate(h0, SA[0,1,1]/sqrt(3)); coupling = model)
    @test h1 == h1´
    # PR #419: unboxed captured variables in blockindices
    @test allocs(Quantica.blockindices, (h0, translate(h0, SA[0,1,1]/sqrt(3)))) == 0
end

@testset "current operator" begin
    h = LP.honeycomb() |> hamiltonian(@onsite((; μ = 0) -> (2-μ)*I) - hopping(SA[0 1; 1 0]), orbitals = 2) |> supercell(2)
    co = current(h, direction = 2)
    c = co(SA[0,0])
    @test c ≈ c'
    @test iszero(diag(c))
    @test all(x -> real(x) ≈ 0, c)
    cp = co[unflat(SA[1,0])]
    cm = co[unflat(SA[-1,0])]
    @test nnz(cp) == nnz(cm) == 2
    @test cp ≈ cm'
    @test all(x -> x[1] ≈ x[2]', zip(nonzeros(cp), nonzeros(cm)))
    @test all(x -> iszero(real(x)), nonzeros(cp))
end

@testset "hamiltonian builder" begin
    b = LP.linear() |> Quantica.builder(orbitals = 2)
    @test b isa Quantica.IJVBuilder
    @test hamiltonian(b) isa Hamiltonian
    Quantica.add!(b, hopping(2I))
    Quantica.add!(b, @onsite((; w = 0) -> w*I))
    Quantica.add!(b, SA[0 1; 1 0], sites(1))
    @test length(Quantica.modifiers(b)) == 1
    h = hamiltonian(b)
    @test h(w=3)[()] == 3*I + SA[0 1; 1 0]
    push!(b, @onsite!((o; w = 0) -> o*w))
    @test length(Quantica.modifiers(b)) == 2
    h = hamiltonian(b)
    @test h(w=3)[()] == 9*I + + SA[0 3; 3 0]
    b = LP.honeycomb() |> Quantica.builder(orbitals = (1,2))
    Quantica.add!(b, SA[0 1; 1 0], sites(2))
    Quantica.add!(b, 2, sites(1))
    h = hamiltonian(b)
    @test h[()] == SA[2 0 0; 0 0 1; 0 1 0]
    b = LP.honeycomb() |> Quantica.builder(orbitals = (1,2))
    Quantica.add!(b, 2I, sites(1:2))
    h = hamiltonian(b)
    @test h[()] == 2I
    b = LP.honeycomb() |> Quantica.builder
    Quantica.add!(b, 2, sites(1:2), sites(1:2))
    h = hamiltonian(b)
    @test all(isequal(2), h[()])
end

@testset "hamiltonian indexing" begin
    h = LP.honeycomb() |> hamiltonian(hopping(I), orbitals = (2, 1)) |> @hopping!((t; p = 1) -> p*t)
    m = h[sites(1), sites(2)]
    @test m isa SparseMatrixCSC
    @test m == SA[1; 0;;]
    @test iszero(h[sites(1), sites(SA[2,3], 2)])
    m = h[cells = 1]
    @test m isa OrbitalSliceMatrix
    @test m == SA[0 0 1; 0 0 0; 1 0 0]
    m = h[sites(2), (; cells = 1)]
    @test m isa SparseMatrixCSC
    @test m == SA[1 0 0]
    m = view(h, sites(2), sites(1))
    @test m isa SubArray
    @test m == SA[1 0]
end

@testset "hamiltonian serializers" begin
    @test serializer(Float64) isa Serializer
    @test_throws ArgumentError serializer(Float64, encoder = (identity, identity), decoder = identity)

    lat = LP.linear() |> supercell(2)
    h0 = lat |> hopping((r, dr) -> im*dr[1])
    h1 = lat |> hopping((r, dr) -> im*dr[1]) - @onsite((r; U = 2) -> U)
    s = serializer(h1)
    @test Quantica.check(s) === nothing
    @test eltype(s) == Quantica.blockeltype(h1)
    @test s isa AppliedSerializer && parent(s) isa Serializer

    s = serializer(Float64, h1, encoder = reim, decoder = splat(complex))
    @test Quantica.check(s) === nothing
    @test h1(U = 3) == deserialize(s, serialize(s; U = 3))
    @test Quantica.call!(h1; U = 3) !== deserialize(s, serialize(s; U = 3))
    @test Quantica.call!(h1; U = 3) === deserialize!(s, serialize(s; U = 3))

    @test Quantica.check(s(U = 3)) === nothing

    h2 = lat |> hamiltonian(@hopping((r, dr; V = 1) -> ifelse(dr[1]>0, V*im*SA[0 2; 1 0], -V*im*SA[0 1; 2 0])) - @onsite((r; U = 2) -> U*I), orbitals = 2);
    s = serializer(Float64, h2, hopselector(), encoder = imag, decoder = x->im*x)
    @test Quantica.check(s) === nothing
    @test h2(U = 3, V = 3) != deserialize(s, serialize(s; U = 3, V = 3))         # U = 3 does not get serialized
    @test h2(U = 3, V = 3) == deserialize(s, serialize(s; V = 3); U = 3, V = 0)  # V = 0 gets overwritten

    encoder = s->reim(s[1,1]), (s, s´) -> SA[imag(s[2,1]), imag(s[1,2])]
    decoder = x -> complex(x[1],x[2])*SA[1 0; 0 1], x -> (im*SA[0 x[2]; x[1] 0], -im*SA[0 x[1]; x[2] 0])
    s = serializer(Float64, h2; encoder, decoder)
    v = serialize(s; U = 3, V = 3)
    @test v isa Vector{Float64}
    @test v == serialize!(complex.(v), s; U = 3, V = 3)
    @test Quantica.check(s) === nothing
    @test length(serialize(s)) == length(s) == 8
    @test h2(U = 3, V = 3) == deserialize(s, serialize(s; U = 3, V = 3))         # U = 3 now does get serialized
    @test h2(U = 3, V = 3) != deserialize(s, serialize(s; V = 3); U = 3, V = 0)  # U = 3 gets overwritten by U = 2 default

    h3 = LP.honeycomb() |> hamiltonian(hopping((r, dr; V = 3) -> V*I) - @onsite((r; U = 2) -> U*I), orbitals = (1,2));
    s = serializer(h3)
    @test Quantica.check(s) === nothing
    v = serialize(s; U = 3, V = 3)
    @test length(v) == length(s) == 4*(2 + 6)
    @test eltype(v) == Quantica.blockeltype(h3)
    @test h3(U = 3, V = 4) == deserialize(s, serialize(s; U = 3, V = 4))
    @test Quantica.call!(h3; U = 3) !== deserialize(s, serialize(s; U = 3))
    @test Quantica.call!(h3; U = 3) === deserialize!(s, serialize(s; U = 3))

    # Serializer -> ParametricHamiltonian conversion
    hs = hamiltonian(serializer(h0; parameter = :mystream))
    @test hs isa ParametricHamiltonian
    @test Quantica.parameter_names(hs) == [:mystream]
    @test h0 == hamiltonian(hs)
    @test hs.modifiers[1].h === hs.h
    hs = hamiltonian(serializer(h1))
    @test hs isa ParametricHamiltonian
    @test hamiltonian(h1) == hamiltonian(hs)
    @test hs.modifiers[2].h === hs.h
    hs´ = Quantica.minimal_callsafe_copy(hs)
    @test hs´.modifiers[2].h === hs´.h

    # Serializer call
    s = serializer(h1)
    @test parent_hamiltonian(s)(; U = 1) == parent_hamiltonian(s(; U = 1))
    @test parent_hamiltonian(s)(; U = 1) !== parent_hamiltonian(s(; U = 1))
    @test call!(parent_hamiltonian(s); U = 1) === parent_hamiltonian(call!(s; U = 1))

    # Serializer as a Modifier
    @test_throws MethodError h1 |> serializer(h0)
    hs = h0 |> serializer(ComplexF64)
    @test hs isa ParametricHamiltonian
    @test hs.modifiers[1].h === hs.h
    hs´ = hs |> serializer(ComplexF64)
    @test hs´.modifiers[1].h === hs´.modifiers[2].h === hs´.h
    s = serializer(h0)
    hss = hs(stream = SA[1,2,3,4])
    @test all((hss[(0,)], hss[(-1,)], hss[(1)]) .== (SA[0 2; 1 0], SA[0 0; 3 0], SA[0 4; 0 0]))

    # Supercell transform
    hs = LP.linear() |> hopping((r, dr) -> im*dr[1]) - @onsite((r; U = 2) -> U) |>
         serializer(ComplexF64, siteselector(), parameter = :onsite)
    @test hs(onsite = SA[1], U = 3)[()] == SA[1;;]
    hs´ = supercell(hs, 2)
    @test hs´(onsite = SA[10,20], U = 3)[()] == SA[10 -im; im 20]
end

@testset "Pauli matrices" begin
    @test σ(0) == σ.I == SA[1 0; 0 1]
    @test σ(1) == σ.x == SA[0 1; 1 0]
    @test σ(2) == σ.y == SA[0 -im; im 0]
    @test σ(3) == σ.z == SA[1 0; 0 -1]
    @test σ(:z, 1) == σ.zx == SA[0 1 0 0; 1 0 0 0; 0 0 0 -1; 0 0 -1 0]
    @test σ((π/2, 0.2)) ≈ σ(1)*cos(0.2) + σ(2)*sin(0.2)
end
