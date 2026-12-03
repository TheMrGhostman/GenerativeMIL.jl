struct PicasoBlocks
    # Ti+1 = MAB(Ti,X) ∈ R^k×d
    MABs::Vector{MultiheadAttentionBlock}
    T::AbstractArray{<:Real} # Template / Induced set
end

struct GeneralizedPicasoBlocks
    # Ti+1 = MAB(Ti, Xi) ∈ R^k×d
    # Xi = MAB(Xi−1, Ti) ∈ R^n×d
    MABs::MultiheadAttentionBlock
    T::AbstractArray{<:Real} # Template / Induced set
end
