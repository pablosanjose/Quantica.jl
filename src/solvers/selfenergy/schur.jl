############################################################################################
# ModeSolution
#region

struct ModeSolution{T}
    incoming_λ::Vector{Complex{T}}                    # incoming (advanced) eigenvalues
    incoming_Φ::Matrix{Complex{T}}                    # incoming (advanced) eigenmodes
    incoming_v::Vector{T}                             # incoming (advanced) velocity factors 1/√(-V_a^p) if propagating, zero otherwise
    outgoing_λ::Vector{Complex{T}}                    # outgoing (retarded) eigenvalues
    outgoing_Φ::Matrix{Complex{T}}                    # outgoing (retarded) eigenmodes
    outgoing_v::Vector{T}                             # outgoing (retarded) velocity factors 1/√(V_r^p) if propagating, zero otherwise
    outgoing_gr::Matrix{Complex{T}}                   # outgoing (retarded) greenfunction gʳ
end

## Constructors ##

# n = number of orbitals in the lead unit cell, d = number of deflated modes
function ModeSolution(::Type{T}, n, d) where {T}
    incoming_λ = zeros(Complex{T}, d)
    incoming_Φ = zeros(Complex{T}, n, d)
    incoming_v = zeros(T, d)
    outgoing_λ = zeros(Complex{T}, d)
    outgoing_Φ = zeros(Complex{T}, n, d)
    outgoing_v = zeros(T, d)
    outgoing_gr = zeros(Complex{T}, n, n)
    return ModeSolution(incoming_λ, incoming_Φ, incoming_v, outgoing_λ, outgoing_Φ, outgoing_v, outgoing_gr)
end

ModeSolution(fsolver::SchurFactorsSolver{T}) where {T} =
    ModeSolution(T, size_undeflated_deflated(fsolver)...)

## API ##

incoming_λ(s::ModeSolution) = s.incoming_λ

incoming_Φ(s::ModeSolution) = s.incoming_Φ

incoming_vfactors(s::ModeSolution) = s.incoming_v

outgoing_λ(s::ModeSolution) = s.outgoing_λ

outgoing_Φ(s::ModeSolution) = s.outgoing_Φ

outgoing_vfactors(s::ModeSolution) = s.outgoing_v

outgoing_gr(s::ModeSolution) = s.outgoing_gr

deflated_dimension(s::ModeSolution) = length(incoming_λ(s))

Base.copy(s::ModeSolution) =
    ModeSolution(copy.((s.incoming_λ, s.incoming_Φ, s.incoming_v, s.outgoing_λ, s.outgoing_Φ, s.outgoing_v, s.outgoing_gr))...)

#endregion

############################################################################################
# SelfEnergy(h, glead::GreenFunctionSchurEmptyLead1D; kw...)
#   Extended self energy solver for deflated ΣL or ΣR Schur factors of lead unitcell
#   See notes on solvers/green/schur.jl
#region

struct SelfEnergySchurSolver{T,B,V<:Union{Missing,Vector{Int}},H<:AbstractHamiltonian} <: ExtendedSelfEnergySolver
    fsolver::SchurFactorsSolver{T,B}
    hlead::H
    isleftside::Bool
    boundary::T
    leadtoparent::V  # orbital index in parent for each orbital in open lead surface
                     # so that Σlead[leadtoparent, leadtoparent] == Σparent
    modes::ModeSolution{T}  # preallocation of mode solution
end


#region ## Constructors ##

SelfEnergySchurSolver(fsolver::SchurFactorsSolver, hlead, side, boundary, parentinds = missing) =
    SelfEnergySchurSolver(fsolver, hlead, isleftside(side), boundary, parentinds, ModeSolution(fsolver))

function isleftside(side::Symbol)
    if side == :L
        return true
    elseif side == :R
        return false
    else
        argerror("Unexpeced side = $side in SelfEnergySchurSolver. Only :L and :R are allowed.")
    end
end

isleftside(b::Bool) = b

isreversed(s::SelfEnergySchurSolver) = s.isleftside

#endregion

#region ## API ##

# This syntax checks that the selected sites of hparent match the L/R surface of the
# semi-infinite lead (possibly by first transforming the lead lattice with `transform`)
# and if so, builds the extended Self Energy directly, using the same intercell coupling of
# the lead, but using the correct site order of hparent
function SelfEnergy(hparent::AbstractHamiltonian, glead::GreenFunctionSchurEmptyLead1D; reverse = false, transform = missing, kw...)
    lsparent = contact_orbslice(hparent; kw...)
    schursolver = solver(glead)
    fsolver = schurfactorsolver(schursolver)
    boundary = schursolver.boundary
    isfinite(boundary) ||
        argerror("The form attach(h, glead; sites...) assumes a semi-infinite lead, but got `boundary = Inf`")

    # we obtain latslice of open surface in gL/gR
    gunit = reverse ? schursolver.gL : schursolver.gR
    blocksizes(blockstructure(gunit)) == blocksizes(blockstructure(hparent)) ||
        argerror("The orbital/sublattice structure of parent and lead Hamiltonians do not match. Maybe you meant to use `attach(h, g1D, coupling; sites...)`?")

    # This is a SelfEnergy for a lead unit cell with a SelfEnergySchurSolver
    Σlead = only(selfenergies(contacts(gunit)))
    lslead = orbslice(Σlead)

    # find lead site index in lslead for each site in lsparent
    leadsites, displacement = lead_siteind_foreach_parent_siteind(lsparent, lslead, transform)

    # convert lead site indices to lead orbital indices using lead's ContactOrbitals
    leadorbs = reordered_site_orbitals(leadsites, cellsdict(contactorbitals(gunit)))

    # translate glead unitcell by displacement, so it overlaps sel sites (modulo transform)
    # we don't do full copy, since you would break === link to fsolver of harmonic matrices
    hlead = copy_lattice(parent(glead))
    transform === missing || Quantica.transform!(hlead, transform)
    translate!(hlead, displacement)

    solver´ = SelfEnergySchurSolver(fsolver, hlead, reverse, boundary, leadorbs)
    return SelfEnergy(solver´, lsparent)
end

# find ordering of lslead sites that match lsparent sites, modulo a displacement
function lead_siteind_foreach_parent_siteind(lsparent, lslead, transform)
    np, nl = nsites(lsparent), nsites(lslead)
    np == nl || argerror("The contact surface has $np sites, which doesn't match the $nl sites in the lead surface")
    sp = collect(sites(lsparent))
    sl = collect(sites(lslead))
    transform === missing || (sl .= transform.(sl))
    displacement = mean(sp) - mean(sl)
    sl .+= Ref(displacement)
    tree = KDTree(sl)
    indslead, dists = nn(tree, sp)
    iszero(chopsmall(maximum(dists))) && allunique(indslead) ||
        argerror("The contact and lead surface sites have the same number of sites but do not match (modulo a displacement). Perhaps an error in the `attach` site selection? Otherwise consider using the `transform` keyword to specify an attachment transformation.")
    return indslead, displacement
end

# This solver produces two solutions (L/R) for the price of one. We can opt out of calling
# it if we know it has already been called, so the solution is already in its call!_output
# skipmodes_internal = false can also be optionally passed to the fsolver call to compute
# the full incoming states
function call!(s::SelfEnergySchurSolver, ω;
               skipsolve_internal = false, skipmodes_internal = true, params...)
    fsolver = s.fsolver
    Rfactors, Lfactors = if skipsolve_internal
        call!_output(fsolver)
    else
        # first apply params to the lead Hamiltonian to update all its harmonics
        call!(s.hlead; params...)
        # gives the Schur equivalents of the (V´,g⁻¹,V) factors for both L and R sides
        skipmodes_internal ? call!(fsolver, ω) : call!(fsolver, ω; modesolver = s)
    end
    factors = maybe_match_parent(ifelse(s.isleftside, Lfactors, Rfactors), s.leadtoparent)
    return factors
end

call!_output(s::SelfEnergySchurSolver) = call!(s, missing; skipsolve_internal = true)

maybe_match_parent((V, ig, V´), leadtoparent) =
    (view(V, leadtoparent, :), ig, view(V´, :, leadtoparent))

maybe_match_parent(factors, ::Missing) = factors

# Scattering API
coupling_to_from_lead(s::SelfEnergySchurSolver) = _coupling_to_from_lead(s, s.leadtoparent)

_coupling_to_from_lead(s, ::Missing) = flat(s.fsolver.hp), flat(s.fsolver.hm)
_coupling_to_from_lead(s, leadtoparent) =
    view(flat(s.fsolver.hp), :, leadtoparent), view(flat(s.fsolver.hm), leadtoparent, :)

couplings_intralead(s::SelfEnergySchurSolver) = isreversed(s) ?
    (flat(s.fsolver.hp), flat(s.fsolver.hm)) :
    (flat(s.fsolver.hm), flat(s.fsolver.hp))

modesolution(s::SelfEnergySchurSolver) = s.modes

schurfactorsolver(s::SelfEnergySchurSolver) = s.fsolver

function minimal_callsafe_copy(s::SelfEnergySchurSolver)
    hlead´ = minimal_callsafe_copy(s.hlead)
    fsolver´ = minimal_callsafe_copy(s.fsolver, hlead´)  # to keep the internal aliasing
    modes´ = copy(modesolution(s))
    s´ = SelfEnergySchurSolver(fsolver´, hlead´, s.isleftside, s.boundary, s.leadtoparent, modes´)
    return s´
end

function selfenergy_plottables(s::SelfEnergySchurSolver, ls::LatticeSlice)
    cells = ifelse(isreversed(s), SA[-1], SA[1])
    p1 = ftuple(s.hlead; selector = siteselector(; cells))
    p2 = (ls, )
    return p1, p2
end

#endregion

#endregion

############################################################################################
# SelfEnergy(h, glead, model::AbstractModel; kw...)
#   Depending on whether glead has zero contacts or not, it yields an Extended or Generic
#       self-energy. Model gives arbitrary couplings to parent Hamiltonian.
#   For the Extended self energy, is uses g⁻¹ = ω-h0-ExtendedSchurΣ  (adds extended sites)
#   V and V´ are SparseMatrixView because they span only the coupled parent <-> unitcell
#       sites, but for Extended they need to be padded with zeros over the extended sites
#region

mutable struct SelfEnergyCouplingSchurSolver{T,G,H,S<:SparseMatrixView,S´<:SparseMatrixView} <: ExtendedSelfEnergySolver
    gunit::G
    hcoupling::H
    V´::S´                                    # aliases a view of hcoupling
    g⁻¹::InverseGreenBlockSparse{Complex{T}}  # aliases the one in solver(gunit)::AppliedSparseLUGreenSolver
    V::S                                      # aliases a view of hcoupling
end

#region ## Constructors ##

# This is similar to SelfEnergyGenericSolver in generic.jl, but <: ExtendedSelfEnergySolver
# It relies on gunit having a AppliedSparseLUGreenSolver, so a sparse g⁻¹ can be extracted
function SelfEnergyCouplingSchurSolver(gunit::GreenFunction{T}, hcoupling::AbstractHamiltonian{T}, nparent) where {T}
    hmatrix = call!_output(hcoupling)
    invgreen = inverse_green(solver(gunit))       # the solver is AppliedSparseLUGreenSolver
    lastflatparent = last(flatrange(hcoupling, nparent))
    size(hmatrix, 1) == lastflatparent + length(orbrange(invgreen)) ||
        internalerror("SelfEnergyCouplingSchurSolver builder: $(size(hmatrix, 1)) != $lastflatparent + $(length(orbrange(invgreen)))")
    parentrng, leadrng = 1:lastflatparent, lastflatparent+1:size(hmatrix, 1)
    sizeV = size(invgreen, 1), lastflatparent
    V = SparseMatrixView(view(hmatrix, leadrng, parentrng), sizeV)
    V´ = SparseMatrixView(view(hmatrix, parentrng, leadrng), reverse(sizeV))
    return SelfEnergyCouplingSchurSolver(gunit, hcoupling, V´, invgreen, V)
end

#endregion

#region ## API ##

# With this syntax we attach the surface unit cell of the lead (left or right) to hparent
# through the model coupling. The lead is transformed with `transform` to align it to
# hparent. Then we apply the model to the 0D lattice of hparent's selected surface plus the
# lead unit cell, and then build an extended self energy
function SelfEnergy(hparent::AbstractHamiltonian, glead::GreenFunctionSchurLead1D, model::AbstractModel;
                    reverse = false, transform = missing, kw...)
    check_lead_contact_reversal(glead, reverse)
    schursolver = solver(glead)
    gunit = copy_lattice(reverse ? schursolver.gL : schursolver.gR)
    lat0lead = lattice(gunit)            # lat0lead is the zero cell of parent(glead)
    hlead = copy_lattice(parent(glead))

    # move hlead and lat0lead to the left or right of boundary (if boundary is finite)
    boundary = schursolver.boundary
    xunit = isfinite(boundary) ? boundary + ifelse(reverse, -1, 1) : zero(boundary)
    if !iszero(xunit)
        bm = bravais_matrix(hlead)
        translate!(hlead, bm * SA[xunit])
        translate!(lat0lead, bm * SA[xunit])
    end

    # apply transform
    if transform !== missing
        transform!(lat0lead, transform)
        transform!(hlead, transform)
    end

    # combine gunit and parent sites into lat0
    lsparent = contact_orbslice(hparent; kw...)
    isempty(lsparent) && argerror("No sites selected in the parent lattice")
    lat0parent = lattice0D(lsparent)
    lat0 = combine(lat0parent, lat0lead)
    nparent, ntotal = nsites(lat0parent), nsites(lat0)

    # apply model to lat0 to get hcoupling
    interblockmodel = interblock(model, 1:nparent, nparent+1:ntotal)
    hcoupling = hamiltonian(lat0, interblockmodel;
        orbitals = vcat(norbitals(hparent, :), norbitals(hlead, :)))

    gslice = glead[cells = SA[xunit]]
    Σs = selfenergies(contacts(glead))

    solver´ = extended_or_regular_solver(Σs, gslice, gunit, hcoupling, nparent)

    return SelfEnergy(solver´, lsparent)
end

# No contacts -> Extended solver
extended_or_regular_solver(::Tuple{}, gslice, gunit, hcoupling, nparent) =
    SelfEnergyCouplingSchurSolver(gunit, hcoupling, nparent)

# With contacts -> Regular Generic solver - see generic.jl
extended_or_regular_solver(::Tuple, gslice, gunit, hcoupling, nparent) =
    SelfEnergyGenericSolver(gslice, hcoupling, nparent)

function call!(s::SelfEnergyCouplingSchurSolver, ω; params...)
    call!(s.hcoupling; params...)
    call!(s.gunit, ω; params...)
    update!(s.V)
    update!(s.V´)
    return matrix(s.V´), matrix(s.g⁻¹), matrix(s.V)
end

call!_output(s::SelfEnergyCouplingSchurSolver) = matrix(s.V´), matrix(s.g⁻¹), matrix(s.V)

# SelfEnergySchurSolver embedded in the unitcell's only self energy
schursolver(s::SelfEnergyCouplingSchurSolver) = solver(only(selfenergies(s.gunit)))

coupling_to_from_lead(s::SelfEnergyCouplingSchurSolver) = matrix_view(s.V), matrix_view(s.V´)

couplings_intralead(s::SelfEnergyCouplingSchurSolver) = couplings_intralead(schursolver(s))

modesolution(s::SelfEnergyCouplingSchurSolver) = modesolution(schursolver(s))

schurfactorsolver(s::SelfEnergyCouplingSchurSolver) = schurfactorsolver(schursolver(s))

isreversed(s::SelfEnergyCouplingSchurSolver) = isreversed(schursolver(s))

function minimal_callsafe_copy(s::SelfEnergyCouplingSchurSolver)
    hcoupling´ = minimal_callsafe_copy(s.hcoupling)
    gunit´ = copy_gunit(s.gunit)
    s´ = SelfEnergyCouplingSchurSolver(gunit´, hcoupling´,
        minimal_callsafe_copy(s.V´, hcoupling´, s.hcoupling),
        inverse_green(solver(gunit´)),      # alias of the invgreen from the solver
        minimal_callsafe_copy(s.V, hcoupling´, s.hcoupling))
    return s´
end

# The hamiltonian of gunit aliases the unit cell harmonic of hlead, which is how it sees its
# parameters. The copies must be aliased too, so we cannot use minimal_callsafe_copy(gunit)
function copy_gunit(gunit)
    contacts´ = minimal_callsafe_copy(contacts(gunit))
    hlead´ = solver(only(selfenergies(contacts´))).hlead
    h0´ = unitcell_hamiltonian(hlead´)
    parent´ = Hamiltonian(lattice(gunit), blockstructure(h0´), harmonics(h0´), bloch(h0´))
    solver´ = minimal_callsafe_copy(solver(gunit), parent´, contacts´)
    return GreenFunction(parent´, solver´, contacts´)
end

function selfenergy_plottables(s::SelfEnergyCouplingSchurSolver, ls::LatticeSlice)
    p1 = ftuple(s.hcoupling; hide = :sites)
    p2 = hamiltonian(s.gunit)
    p3 = ls
    return (p1, p2, p3)
end

check_lead_contact_reversal(::GreenFunctionSchurLead1D, reverse) =
    reverse && @warn "Using `reverse` on a lead with additional contacts. Note that contacts will not be reversed, only the Bravais vectors of the lead"

check_lead_contact_reversal(::GreenFunctionSchurEmptyLead1D, reverse) = nothing

#endregion

#endregion

############################################################################################
# SelfEnergy(h, glead::GreenFunctionSchurLead1D; kw...)
#   Regular (Generic) self energy, since Extended is not possible for lead with contacts
#   Otherwise equivalent to SelfEnergy(h, glead::GreenFunctionSchurEmptyLead1D; kw...)
#   reverse is not allowed since lead contacts cannot be reversed
#region

function SelfEnergy(hparent::AbstractHamiltonian, glead::GreenFunctionSchurLead1D; reverse = false, transform = missing, sites...)
    blocksizes(blockstructure(glead)) == blocksizes(blockstructure(hparent)) ||
        argerror("The orbital/sublattice structure of parent and lead Hamiltonians do not match")
    check_lead_contact_reversal(glead, reverse)
    # find boundary ± 1
    schursolver = solver(glead)
    boundary = schursolver.boundary
    isfinite(boundary) ||
        argerror("The form attach(h, glead; sites...) assumes a semi-infinite lead, but got `boundary = Inf`")
    xunit = boundary + ifelse(reverse, -1, 1)
    gslice = glead[cells = SA[xunit]]
    # lattice slices for parent and lead unit cell
    lsparent = contact_orbslice(hparent; sites...)
    # Compute lslead as lead unicell surface:
    #   gL and gR are unitcell GreenFunctions with ΣL and ΣR, but same ordering as gslice
        gunit = reverse ? schursolver.gL : schursolver.gR
        Σlead = only(selfenergies(contacts(gunit)))
        lslead = orbslice(Σlead)
    # find lead site index in lslead for each site in lsparent
    leadsites, displacement = lead_siteind_foreach_parent_siteind(lsparent, lslead, transform)
    displacement += bravais_matrix(hamiltonian(glead)) * SA[xunit]
    # convert lead site indices to lead orbital indices using lead's ContactOrbitals
    leadorbs = reordered_site_orbitals(leadsites, cellsdict(contactorbitals(glead)))

    # build V and V´ as a leadorbs reordering of inter-cell harmonics of hcoupling
    hcoupling = copy_lattice(hamiltonian(glead))  # careful, not parent, which could be a ParametricHamiltonian
    h₊₁, h₋₁ = reverse ? (hcoupling[SA[-1]], hcoupling[SA[1]]) : (hcoupling[SA[1]], hcoupling[SA[-1]])
    V  = SparseMatrixView(view(h₊₁, :, leadorbs))
    V´ = SparseMatrixView(view(h₋₁, leadorbs, :))

    # transform hcoupling (note that we did copy_lattice, so this preserves glead's lattice)
    transform === missing || Quantica.transform!(hcoupling, transform)
    translate!(hcoupling, displacement)

    solver´ = SelfEnergyGenericSolver(gslice, hcoupling, V´, V)
    return SelfEnergy(solver´, lsparent)
end

#endregion
