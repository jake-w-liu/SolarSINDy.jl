include("julia_boost.jl")

# One fold: the fitted model and its predictions for the columns `indices` of the design.
function boost(data::JuliaBoost.Data,options,rounds,design,indices)
    model = JuliaBoost.fit(data,options,rounds)
    return model,JuliaBoost.prediction(model,design,indices)
end

# The portable model averages Float32 leaves. Rounding each leaf before
# summation can change a saved prediction even when all trees are correct.
# Use the deployed representation on held issues, keeping the individual
# out-of-fold fits at their original precision on training rows.
function held_prediction(models::AbstractVector{JuliaBoost.Model}, design, indices)
    Base.require_one_based_indexing(design)
    io = IOBuffer()
    JuliaBoost.write_ensemble(io,"held",models)
    forest = SF.read_ensemble(IOBuffer(take!(io)))
    SF.input_count(forest) <= size(design,1) == first(models).inputs ||
        throw(DimensionMismatch("wrong held design width"))
    return map(indices) do i
        x = SF.checked_tree_inputs(view(design,:,i))
        SF.unchecked_tree_sum(forest,x)
    end
end
