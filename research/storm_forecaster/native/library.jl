# Select the trainer once per run. Keep the reference engine and its
# historical fit settings available for controlled comparisons.
function tree_engine()
    name = get(ENV,"STORM_TREE_ENGINE","julia")
    name == "lightgbm" && return :lightgbm
    name == "julia" && return :julia
    error("STORM_TREE_ENGINE must be lightgbm or julia")
end

const LIGHTGBM_VERSION = "4.7.0"
const ENGINE_FILE = "lib_lightgbm." * Libdl.dlext
const ENGINE_DIR = joinpath(first(DEPOT_PATH),"solarsindy","lightgbm",LIGHTGBM_VERSION,string(Sys.MACHINE))
const LIBRARY = get(ENV,"STORM_LIGHTGBM_LIBRARY",joinpath(ENGINE_DIR,ENGINE_FILE))
const ENGINE_HASHES = Dict(
    "so"=>"38c642ab2ac37312e414ce4c723358ad48f0cd51703b5c7ca30f96bdd131e21d",
    "dll"=>"c89524b9913016a2f07bcfd795ba931b93c2a97b2775aa903cc3ef8ae1571834",
    "dylib"=>"e4b2225fa7a946894be28422d4f53cdc7d2e5f195ff236ea1b012a1db2949345")
function check_engine(path=LIBRARY)
    isabspath(path) && isfile(path) || error("run setup_training.jl or supply an absolute STORM_LIGHTGBM_LIBRARY path")
    if !haskey(ENV,"STORM_LIGHTGBM_LIBRARY")
        open(io->bytes2hex(sha256(io)),path) == ENGINE_HASHES[Libdl.dlext] ||
            error("unexpected LightGBM checksum, refusing to load")
    end
    return path
end
