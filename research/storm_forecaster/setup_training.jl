# One-time setup. The Julia trainer needs only the research project.
using Pkg, Downloads, Libdl, SHA
Pkg.activate(joinpath(@__DIR__,"native"))
Pkg.instantiate()
include("native/library.jl")
function install_engine()
    if !haskey(ENV,"STORM_LIGHTGBM_LIBRARY") && !ispath(LIBRARY)
        Sys.ARCH == :x86_64 && (Sys.islinux() || Sys.iswindows() || Sys.isapple()) ||
            error("supply a native LightGBM $LIGHTGBM_VERSION build with STORM_LIGHTGBM_LIBRARY")
        mkpath(ENGINE_DIR)
        mktempdir(ENGINE_DIR) do tmp
            file = joinpath(tmp,ENGINE_FILE)
            url = "https://github.com/microsoft/LightGBM/releases/download/v$LIGHTGBM_VERSION/$ENGINE_FILE"
            for attempt in 1:4
                try
                    Downloads.download(url,file; timeout=120)
                    break
                catch err
                    err isa Downloads.RequestError && attempt<4 || rethrow()
                    sleep(2.0^(attempt-1))
                end
            end
            check_engine(file)
            mv(file,LIBRARY)
        end
    end
    handle = Libdl.dlopen(check_engine())
    try
        for sym in (:LGBM_GetLastError,:LGBM_DatasetCreateFromMat,:LGBM_DatasetSetField,
                    :LGBM_DatasetFree,:LGBM_BoosterCreate,:LGBM_BoosterFree,
                    :LGBM_BoosterUpdateOneIter,:LGBM_BoosterPredictForMat,:LGBM_BoosterSaveModelToString)
            Libdl.dlsym(handle,sym)
        end
    finally
        Libdl.dlclose(handle)
    end
    println("Verified LightGBM interface at ",LIBRARY)
end
if tree_engine() === :lightgbm
    install_engine()
else
    println("Julia tree training is ready")
end
