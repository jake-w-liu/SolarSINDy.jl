# Shared by the independent verification tools. Validate against the frozen
# parameter schema inferred from the two sets of input names. The note is
# descriptive only and does not identify a version.
function checked_file(path)
    before = R.filehash(path)
    z = R.TOML.parsefile(path)
    v = haskey(z["other_activity"],"storm_share") ? "1" : haskey(z["cme_size"],"soon") ? "2" : "2.1"
    p = R.parameters(path,v)
    model = R.C.load_model(path)
    before==R.filehash(path) || error("parameter file changed during validation at $path")
    (;path,version=v,p,model,content=z,sha=before)
end
