############################################################################################
# Ranged
#   Wrapper to hold data with an associated, mutable range
#region

mutable struct Ranged{V,T}
    const data::V
    range::Tuple{T,T}
end

const RangedVector{T<:AbstractFloat} = Ranged{Vector{T},T}

Ranged(v, (min, max)::Tuple) = Ranged(v, (float(min), float(max)))

RangedVector(v::Vector{T}) where {T} = Ranged(v, (-T(Inf), T(Inf)))

function updated_range!(v::RangedVector{T}) where {T}
    if v.range == (-T(Inf), T(Inf))
        v.range = safeextrema(v.data)
    end
    return v.range
end

safeextrema(v::Vector{T}) where {T} = isempty(v) ? (T(0), T(1)) : extrema(v)

jointextrema(v::Vector, v´::Vector) = jointextrema(safeextrema(v), safeextrema(v´))
jointextrema(v::RangedVector, v´::RangedVector) = jointextrema(updated_range!(v), updated_range!(v´))
jointextrema((min1, max1)::Tuple{Real,Real}, (min2, max2)::Tuple{Real,Real}) = (min(min1, min2), max(max1, max2))

Base.push!(v::RangedVector, x) = push!(v.data, x)

## API ##

ranged(v, (min, max)::Tuple) = Ranged(v, (min, max))
ranged(v, min, max) = Ranged(v, (min, max))

#endregion

############################################################################################
# Misc tools
#region

# (r, dr) of a hop from r1 to r2
rdr((r1, r2)::Pair) = (0.5 * (r1 + r2), r2 - r1)
# (r, dr) of a hop from rj to ri + Adn, with Adn a Bravais vector. dr is exactly antisymmetric
# under (rj, ri, Adn) -> (ri, rj, -Adn), so f(dr) gives exactly adjoint hoppings
rdr((rj, ri)::Pair, Adn) = (0.5 * (rj + (ri + Adn)), (ri - rj) + Adn)

@inline tuplejoin() = ()
@inline tuplejoin(x) = x
@inline tuplejoin(x, y) = (x..., y...)
@inline tuplejoin(x, y, z...) = (x..., tuplejoin(y, z...)...)

@inline tupleflatten() = ()
@inline tupleflatten(x::Tuple) = x
@inline tupleflatten(x0, xs...) = tupleflatten((x0,), xs...)
@inline tupleflatten(x0::Tuple, x1, xs...) = tupleflatten((x0..., x1), xs...)
@inline tupleflatten(x0::Tuple, x1::Tuple, xs...) = tupleflatten((x0..., x1...), xs...)

tuplefill(x, ::Val{N}) where {N} = ntuple(Returns(x), Val(N))

padtuple(t, x, N) = ntuple(i -> i <= length(t) ? t[i] : x, N)

@inline tupletake(x, ::Val{N}) where {N} = ntuple(i -> x[i], Val(N))

@inline function smatrixtake(s::SMatrix, ::Val{N}) where {N}
    is = SVector{N,Int}(1:N)
    return s[is, is]
end

# find indices in range 1:L that are not in inds, assuming inds is sorted and unique
inds_complement(val, inds::SVector) = SVector(inds_complement(val, Tuple(inds)))
inds_complement(::Val{L}, inds::NTuple{L´,Integer}) where {L,L´} =
    _inds_complement(ntuple(zero, Val(L-L´)), 1, 1, inds...)

function _inds_complement(v::NTuple{N}, vn, rn, i, inds...) where {N}
    if i != rn
        # static analog of v[vn] = rn
        v´ = ntuple(i -> ifelse(i == vn, rn, v[i]), Val(N))
        return _inds_complement(v´, vn+1, rn+1, inds...)
    else
        return _inds_complement(v, vn, rn+1, i, inds...)
    end
end
_inds_complement(v, vn, rn) = v

# repeated elements in an integer array
onlyrepeated(v) = onlyrepeated!(copy(v))
function onlyrepeated!(v)
    sort!(v)
    i´ = 0
    for (i, rng) in enumerate(equalruns(v))
        if length(rng) > 1
            i´ += 1
            v[i´] = v[first(rng)]
        end
    end
    resize!(v, i´)
    return v
end

@noinline internalerror(func::String) =
    throw(ErrorException("Internal error in $func. Please file a bug report at https://github.com/pablosanjose/Quantica.jl/issues"))

@noinline argerror(msg) = throw(ArgumentError(msg))

@noinline boundserror(m, i) = throw(BoundsError(m, i))

@noinline checkmatrixsize(::UniformScaling, s) = nothing
@noinline checkmatrixsize(val, s) = (size(val, 1), size(val, 2)) == s ||
    throw(ArgumentError("Expected a block or matrix of size $s, got size $((size(val, 1), size(val, 2)))"))

@noinline function_not_defined(name) = argerror("Function $name not defined for the requested types")

unitvector(i, ::Type{SVector{L,T}}) where {L,T} =
    SVector{L,T}(ntuple(j -> j == i ? one(T) : zero(T), Val(L)))

function padright(pt, ::Val{L}) where {L}
    T = eltype(pt)
    L´ = length(pt)
    return SVector(ntuple(i -> i > L´ ? zero(T) : pt[i], Val(L)))
end

function boundingbox(positions)
    isempty(positions) && argerror("Cannot find bounding box of an empty collection")
    posmin = posmax = first(positions)
    for pos in positions
        posmin = min.(posmin, pos)
        posmax = max.(posmax, pos)
    end
    return (posmin, posmax)
end

copy_ifnotmissing(::Missing) = missing
copy_ifnotmissing(d) = copy(d)

copyview(v::SubArray) = view(copy(parent(v)), parentindices(v)...)

typename(::T) where {T} = nameof(T)

chopsmall(x::T, atol = sqrt(eps(real(T)))) where {T<:Real} =
    ifelse(abs(x) < atol, zero(T), x)
chopsmall(x::C, atol = sqrt(eps(real(C)))) where {C<:Complex} =
    chopsmall(real(x), atol) + im*chopsmall(imag(x), atol)
chopsmall(xs, atol) = chopsmall.(xs, Ref(atol))
chopsmall(xs) = chopsmall.(xs)
chopsmall(xs::UniformScaling, atol...) = I * chopsmall(xs.λ, atol...)

mul_scalar_or_array!(x::Number, factor) = factor * x
mul_scalar_or_array!(x::Tuple, factor) = factor .* x
mul_scalar_or_array!(x::AbstractArray, factor) = (x .*= factor; x)

function mortar(ms::AbstractMatrix{<:AbstractMatrix{C}}) where {C<:Number}
    isempty(ms) && return Matrix{C}(undef, 0, 0)
    ax1, ax2 = axes(ms, 1), axes(ms, 2)
    i1, j1 = first(ax1), first(ax2)
    total_rows = sum(i -> size(ms[i, j1], 1), ax1)
    total_cols = sum(j -> size(ms[i1, j], 2), ax2)
    mat = Matrix{C}(undef, total_rows, total_cols)
    coff = 0
    for j in ax2
        ncols = size(ms[i1, j], 2)
        roff = 0
        for i in ax1
            src = ms[i, j]
            nrows = size(ms[i, j1], 1)
            (size(src, 1) == nrows && size(src, 2) == ncols) ||
                throw(DimensionMismatch("mortar: inconsistent block dimensions at ($i, $j)"))
            Rdst = CartesianIndices((roff + 1 : roff + nrows, coff + 1 : coff + ncols))
            copyto!(mat, Rdst, src, CartesianIndices(src))

            roff += nrows
        end
        coff += ncols
    end
    return mat
end

#equivalent with SparseMatrixCSC
function mortar(ms::AbstractMatrix{M}) where {C<:Number,M<:SparseMatrixCSC{C}}
    isempty(ms) && return convert(SparseMatrixCSC{C,Int}, ms)
    mrows = size.(ms, 1)
    mcols = size.(ms, 2)
    allequal(eachrow(mcols)) && allequal(eachcol(mrows)) ||
        internalerror("mortar: inconsistent rows or columns")
    totalrows = sum(i -> size(ms[i, 1], 1), axes(ms, 1))
    totalcols = sum(i -> size(ms[1, i], 2), axes(ms, 2))
    totalnnz = sum(nnz, ms)
    b = CSC{C}(totalcols, totalnnz)
    for mj in axes(ms, 2), col in axes(ms[1, mj], 2)
        rowoffset = 0
        for mi in axes(ms, 1)
            m = ms[mi, mj]
            for ptr in nzrange(m, col)
                row = rowoffset + rowvals(m)[ptr]
                val = nonzeros(m)[ptr]
                pushtocolumn!(b, row, val)
            end
            rowoffset += size(m, 1)
        end
        finalizecolumn!(b)
    end
    return sparse(b, totalrows, totalcols)
end

# # faspath for generators or other collections
mortar(ms) = length(ms) == 1 ? only(ms) : mortar(collect(ms))

# equivalent to mat = I[:, cols]. Useful for Green function source
# no check of mat size vs cols is done
function one!(mat::AbstractArray{T}, cols = axes(mat, 2)) where {T}
    fill!(mat, zero(T))
    for (col, row) in enumerate(cols)
        mat[row, col] = one(T)
    end
    return mat
end

one!(mat::AbstractArray, ::Colon) = one!(mat)

lengths_to_offsets(v::NTuple{<:Any,Integer}) = (0, cumsum(v)...)
lengths_to_offsets(v) = prepend!(cumsum(v), 0)
lengths_to_offsets(f::Function, v) = prepend!(accumulate((i,j) -> i + f(j), v; init = 0), 0)

# remove elements of xs after and including the first for which f(x) is true
function cut_tail!(f, xs)
    i = 1
    for outer i in eachindex(xs)
        f(xs[i]) && break
    end
    resize!(xs, i-1)
    return xs
end

# m×n matrix aliasing the first m*n elements of buf, which grows if needed. It is
# reshape of a view so that buf stays resizable (reshape(buf) would block resize!(buf))
function matrix_view!(buf::Vector, m, n)
    length(buf) < m*n && resize!(buf, m*n)
    return reshape(view(buf, 1:m*n), m, n)
end

# fast tr(A*B)
trace_prod(A, B) = (check_sizes(A,B); unsafe_trace_prod(A, B))

unsafe_trace_prod(A::AbstractMatrix, B::AbstractMatrix) = sum(splat(*), zip(transpose(A), B))
unsafe_trace_prod(A::Number, B::AbstractMatrix) = A*tr(B)
unsafe_trace_prod(A::AbstractMatrix, B::Number) = unsafe_trace_prod(B, A)
unsafe_trace_prod(A::UniformScaling, B::AbstractMatrix) = A.λ*tr(B)
unsafe_trace_prod(A::AbstractMatrix, B::UniformScaling) = unsafe_trace_prod(B, A)
unsafe_trace_prod(A::Diagonal, B::Diagonal) = sum(i -> A[i] * B[i], axes(A,1))
unsafe_trace_prod(A::Diagonal, B::AbstractMatrix) = sum(i -> A[i] * B[i, i], axes(A,1))
unsafe_trace_prod(A::AbstractMatrix, B::Diagonal) = unsafe_trace_prod(B, A)
unsafe_trace_prod(A::Diagonal, B::Number) = only(A) * B
unsafe_trace_prod(A::Number, B::Diagonal) = unsafe_trace_prod(B, A)
unsafe_trace_prod(A::Union{SMatrix,UniformScaling,Number}, B::Union{SMatrix,UniformScaling,Number}) =
     tr(A*B)

check_sizes(A::AbstractMatrix,B::AbstractMatrix) = size(A,2) == size(B,1) ||
    throw(DimensionMismatch("A has dimensions $(size(A)) but B has dimensions $(size(B))"))
check_sizes(_, _) = nothing

# as LinearAlgebra's generic ishermitian, but up to |A[i,j] - adjoint(A[j,i])| <= rtol * max|A|.
# rtol is at the rounding level: it absorbs rounding asymmetries in user-defined models, but not
# small physical anti-Hermitian terms (e.g. a tiny iη broadening)
function ishermitian_approx(A::DenseMatrix{T}; rtol = 64 * eps(real(float(T)))) where {T<:Number}
    indsm, indsn = axes(A)
    indsm == indsn || return false
    # abs2 avoids a hypot per element, and the loop is column-major for cache efficiency
    atol2 = rtol^2 * maximum(abs2, A; init = zero(real(float(T))))
    @inbounds for j in indsn, i in first(indsm):j
        abs2(A[i, j] - adjoint(A[j, i])) <= atol2 || return false
    end
    return true
end

# Taken from Base julia, now deprecated there
function permute!!(a, p::AbstractVector{<:Integer})
    Base.require_one_based_indexing(a, p)
    count = 0
    start = 0
    while count < length(a)
        ptr = start = findnext(!iszero, p, start+1)::Int
        temp = a[start]
        next = p[start]
        count += 1
        while next != start
            a[ptr] = a[next]
            p[ptr] = 0
            ptr = next
            next = p[next]
            count += 1
        end
        a[ptr] = temp
        p[ptr] = 0
    end
    a
end

# like permute!! applied to each row of a, in-place in a (overwriting p).
function permutecols!!(a::AbstractMatrix, p::AbstractVector{<:Integer})
    Base.require_one_based_indexing(a, p)
    count = 0
    start = 0
    while count < length(p)
        ptr = start = findnext(!iszero, p, start+1)::Int
        next = p[start]
        count += 1
        while next != start
            swapcols!(a, ptr, next)
            p[ptr] = 0
            ptr = next
            next = p[next]
            count += 1
        end
        p[ptr] = 0
    end
    a
end

Base.@propagate_inbounds function swapcols!(a::AbstractMatrix, i, j)
    i == j && return
    cols = axes(a,2)
    @boundscheck i in cols || throw(BoundsError(a, (:,i)))
    @boundscheck j in cols || throw(BoundsError(a, (:,j)))
    for k in axes(a,1)
        @inbounds a[k,i],a[k,j] = a[k,j],a[k,i]
    end
end

is_square(a::AbstractMatrix) = size(a, 1) == size(a, 2)
is_square(a) = false

maybe_broadcast!(::typeof(identity), x) = x
maybe_broadcast!(f, x) = (x .= f.(x); x)

#endregion

############################################################################################
# SparseMatrixCSC tools
# all merged_* functions assume matching structure of sparse matrices
#region

function sparse_pointer(mat::AbstractSparseMatrixCSC, (row, col))
    rows = rowvals(mat)
    for ptr in nzrange(mat, col)
        rows[ptr] == row && return ptr
    end
    argerror("Element ($row, $col) not stored in sparse matrix")
end

function nnzdiag(b::AbstractSparseMatrixCSC)
    count = 0
    rowptrs = rowvals(b)
    for col in 1:size(b, 2)
        for ptr in nzrange(b, col)
            rowptrs[ptr] == col && (count += 1; break)
        end
    end
    return count
end

stored_rows(m::AbstractSparseMatrixCSC) = unique!(sort!(copy(rowvals(m))))

function stored_cols(m::AbstractSparseMatrixCSC)
    cols = Int[]
    for col in axes(m, 2)
        isempty(nzrange(m, col)) || push!(cols, col)
    end
    return cols
end

# as copy!(dst, src[:, cols]) for a dense dst, without the intermediate sparse slice
function copy_columns!(dst::AbstractMatrix, src::AbstractSparseMatrixCSC, cols)
    fill!(dst, zero(eltype(dst)))
    rows, vals = rowvals(src), nonzeros(src)
    for (k, col) in enumerate(cols), ptr in nzrange(src, col)
        dst[rows[ptr], k] = vals[ptr]
    end
    return dst
end

# merge several sparse matrices onto the first using only structural zeros
function merge_sparse(mats, ::Type{B} = eltype(first(mats))) where {B}
    mat0 = first(mats)
    nrows, ncols = size(mat0)
    nrows == ncols || throw(ArgumentError("Internal error: matrix not square"))
    nnzguess = sum(mat -> nnz(mat), mats)
    collector = CSC{B}(ncols, nnzguess)
    for col in 1:ncols
        for (n, mat) in enumerate(mats)
            vals = nonzeros(mat)
            rows = rowvals(mat)
            for p in nzrange(mat, col)
                val = zero(B)
                row = rows[p]
                pushtocolumn!(collector, row, val, false) # skips repeated rows
            end
        end
        finalizecolumn!(collector)
    end
    matrix = sparse(collector, ncols, ncols)
    return matrix
end

# Escape hatch to mutate a ReadOnlyArray
unlock(a::ReadOnlyArray) = parent(a)

# (A[i, j], true) if stored, (0, false) otherwise. Binary search over the rows of column j,
# like A[i, j] but without its overhead, for hot loops
function stored_or_zero(A::SparseMatrixCSC, i, j)
    rows, colptr = rowvals(A), getcolptr(A)
    lo, hi = Int(colptr[j]), Int(colptr[j+1]) - 1
    @inbounds while lo <= hi
        mid = (lo + hi) >>> 1
        r = rows[mid]
        r == i && return nonzeros(A)[mid], true
        r < i ? (lo = mid + 1) : (hi = mid - 1)
    end
    return zero(eltype(A)), false
end

# In-place muladd(A, b, C), i.e. C .+= b * A (+ b´ * A´), preserving the
# structure of C, which must include those of A (and A´), hence "merged". With
# two terms, they are summed before accumulating, with plain * and +, so C stays
# bitwise Hermitian if it was and A´ == A', b´ == conj(b) (or A == A', b real
# with one term).
function merged_muladd!(C::SparseMatrixCSC, A::SparseMatrixCSC, b::Number)
    size(A) == size(C) || throw(DimensionMismatch("merged_muladd!: size mismatch"))
    rowsC, valsC = rowvals(C), nonzeros(C)
    rowsA, valsA = rowvals(A), nonzeros(A)
    if length(valsA) == length(valsC)  # same structure, since C includes that of A
        @. valsC += b * valsA
        return C
    end
    for col in axes(C, 2)
        ptrsA = nzrange(A, col)
        ptrA = first(ptrsA)
        for ptrC in nzrange(C, col)
            # does A have any stored entries in this column? Otherwise, next column
            ptrA in ptrsA || break
            if rowsA[ptrA] == rowsC[ptrC]
                valsC[ptrC] += b * valsA[ptrA]
                ptrA += 1
            end
        end
    end
    return C
end

function merged_muladd!(C::SparseMatrixCSC, A::SparseMatrixCSC, b::Number, A´::SparseMatrixCSC, b´::Number)
    size(A) == size(A´) == size(C) || throw(DimensionMismatch("merged_muladd!: size mismatch"))
    rowsC, valsC = rowvals(C), nonzeros(C)
    rowsA, valsA = rowvals(A), nonzeros(A)
    rowsA´, valsA´ = rowvals(A´), nonzeros(A´)
    if length(valsA) == length(valsA´) == length(valsC)  # same structure for all three
        @. valsC += b * valsA + b´ * valsA´
        return C
    end
    for col in axes(C, 2)
        ptrsA, ptrsA´ = nzrange(A, col), nzrange(A´, col)
        ptrA, ptrA´ = first(ptrsA), first(ptrsA´)
        for ptrC in nzrange(C, col)
            row = rowsC[ptrC]
            # whether A and A´ have still stored entries pending to add in this col
            inA, inA´ = ptrA in ptrsA, ptrA´ in ptrsA´
            inA || inA´ || break
            # If either does, is the current C row the row of the current A or A´ stored entry.
            addA = (inA && rowsA[ptrA] == row)
            addA´ = (inA´ && rowsA´[ptrA´] == row)
            if addA && addA´
                valsC[ptrC] += b * valsA[ptrA] + b´ * valsA´[ptrA´]
            elseif addA
                valsC[ptrC] += b * valsA[ptrA]
            elseif addA´
                valsC[ptrC] += b´ * valsA´[ptrA´]
            end
            # advance to next stored entry if they have been added
            ptrA += addA
            ptrA´ += addA´
        end
    end
    return C
end

#endregion

############################################################################################
# LAPACK tools and workspaces
#   Wrapper for LAPACK's tgevc! to compute the right eigenvectors of a matrix pencil (A, B)
#   Non-allocating LinearAlgebra equivalents using FastLapackInterface workspaces:
#   xxx_ws!(ws, args...) works as LinearAlgebra's xxx!(args...), but its results are ws buffers
#     eigvals_ws!(::GeneralizedEigenWs, A, B), eigen_ws!(::HermitianEigenWs, A),
#     eigen_ws!(::EigenWs, A), svdvals_ws!(::Union{SVDsddWs,MissingWorkspace}, A)
#   svd_workspace(T) builds an SVDsddWs, or a MissingWorkspace for non-BLAS types
#region

using LinearAlgebra: BlasComplex, BlasInt, checksquare, require_one_based_indexing, chkstride1
using LinearAlgebra.LAPACK: liblapack, chklapackerror
using LinearAlgebra.BLAS: @blasfunc

# Complex types only (ztgevc_, ctgevc_): our Schur pencils are always complex
for (tgevc, elty, relty) in ((:ztgevc_, :ComplexF64, :Float64),
                             (:ctgevc_, :ComplexF32, :Float32))
    @eval begin
        function tgevc!(side::AbstractChar, howmny::AbstractChar, select::AbstractVector{BlasInt},
                        S::AbstractMatrix{$elty}, P::AbstractMatrix{$elty},
                        VL::AbstractMatrix{$elty}, VR::AbstractMatrix{$elty})
            require_one_based_indexing(S, P, VL, VR)
            chkstride1(S, P, VL, VR)
            n = checksquare(S)
            checksquare(P) == n || throw(DimensionMismatch("P must have same dimensions as S"))

            ldvl  = max(1, stride(VL, 2))
            ldvr  = max(1, stride(VR, 2))
            mm    = max(1, size(VR, 2))
            m     = Ref{BlasInt}(0)
            work  = Vector{$elty}(undef, 2n)
            rwork = Vector{$relty}(undef, 2n)
            info  = Ref{BlasInt}(0)

            ccall((@blasfunc($tgevc), liblapack), Cvoid,
                (Ref{UInt8}, Ref{UInt8}, Ptr{BlasInt}, Ref{BlasInt},
                 Ptr{$elty}, Ref{BlasInt}, Ptr{$elty}, Ref{BlasInt},
                 Ptr{$elty}, Ref{BlasInt}, Ptr{$elty}, Ref{BlasInt},
                 Ref{BlasInt}, Ptr{BlasInt}, Ptr{$elty}, Ptr{$relty}, Ptr{BlasInt}),
                side, howmny, select, n,
                S, max(1, stride(S, 2)), P, max(1, stride(P, 2)),
                VL, ldvl, VR, ldvr,
                mm, m, work, rwork, info)

            chklapackerror(info[])
            return VR
        end
    end
end

# as eigvals!(A, B) -> (α, β), with eigenvalues λs = α ./ β (unsorted), but α and β are ws
# buffers, overwritten by the next call. Callers must not resize them.
function eigvals_ws!(ws::GeneralizedEigenWs, A, B)
    α, β = LAPACK.ggev!(ws, 'N', 'N', A, B)
    return α, β
end

# as eigen!(Hermitian(A)) -> (ϵs, ψs), but ϵs and ψs are ws buffers, overwritten by the next call
eigen_ws!(ws::HermitianEigenWs, A) =
    LAPACK.syevr!(ws, 'V', 'A', 'U', A, 0.0, 0.0, 0, 0, -1.0)

# as eigen!(A) for a non-Hermitian complex A -> (λs, ψs), but unsorted, and λs and ψs are ws
# buffers, overwritten by the next call
function eigen_ws!(ws::EigenWs{<:BlasComplex}, A)
    _, λs, _, ψs = LAPACK.geevx!(ws, 'B', 'N', 'V', 'N', A)  # (A, W, VL, VR, ...) if complex
    return λs, ψs
end

# SVD workspace for svdvals_ws!, or MissingWorkspace for non-BLAS types (e.g. ComplexF16)
# The initial 2×2 size is a placeholder, svdvals_ws! grows ws as needed (see maybe_grow_ws!).
# 2×2 is the smallest size used by connection_rank!, which skips the SVD for 1×n or n×1
svd_workspace(::Type{C}) where {C<:BlasComplex} = SVDsddWs(Matrix{C}(undef, 2, 2); job = 'N')
svd_workspace(_) = MissingWorkspace()

# as svdvals!(A), but the result is a view of a ws buffer, overwritten by the next call
function svdvals_ws!(ws::SVDsddWs, A)
    maybe_grow_ws!(ws, A)
    _, S, _ = LAPACK.gesdd!(ws, 'N', A)
    return view(S, 1:min(size(A)...))
end

svdvals_ws!(::MissingWorkspace, A) = svdvals(A)

# Grow ws, if needed, so that it can be used with A. It never shrinks, so that alternating
# sizes of A don't resize ws on every call. Only for ws whose xxx_ws! results are views
# into ws buffers. FastLapackInterface's gesdd! skips its own size check for job = 'N'.
function maybe_grow_ws!(ws::SVDsddWs, A)
    m, n = size(A)
    M, N = size(ws.U, 1), size(ws.VT, 1)  # U and VT are M×0 and N×0 for job = 'N'
    m <= M && n <= N || resize!(ws, similar(A, max(m, M), max(n, N)); job = 'N')
    return ws
end

#endregion
