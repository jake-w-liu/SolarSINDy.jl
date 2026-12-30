# Independent synthetic NPZ writer for testing archived tables. Event labels
# are fixed-width little-endian UTF-32 strings in the original NPY format.
function add_issue_column(input,output,labels)
    source = NPZ.ZipFile.Reader(input)
    dest = NPZ.ZipFile.Writer(output)
    try
        for member in source.files
            write(NPZ.ZipFile.addfile(dest,member.name),read(member))
        end
        file = NPZ.ZipFile.addfile(dest,"w_issue.npy")
        width = maximum(length,labels)
        header = "{'descr': '<U$width', 'fortran_order': False, 'shape': ($(length(labels)),), }"
        header *= repeat(" ",mod(-11-ncodeunits(header),64))*"\n"
        write(file,UInt8[0x93,0x4e,0x55,0x4d,0x50,0x59,1,0])
        write(file,htol(UInt16(ncodeunits(header))),header)
        for label in labels, i in 1:width
            write(file,htol(i<=length(label) ? UInt32(label[i]) : UInt32(0)))
        end
    finally
        close(source)
        close(dest)
    end
end
function fixture_tables(folder,data)
    mkpath(folder)
    for (k,rows) in pairs(data)
        columns = Dict{String,Any}("until"=>R.hours("2026-12-01"))
        for name in (:t,:opens,:closes,:depth,:season,:recurrence,:in_progress)
            columns["w_"*String(name)] = getfield.(rows,name)
        end
        for key in fieldnames(R.WindState)
            columns["w_"*String(key)] = [w.state[key] for w in rows]
        end
        columns["c_row"] = Int64[i-1 for (i,w) in pairs(rows) for _ in w.clouds]
        for key in fieldnames(R.Cloud)
            columns["c_"*String(key)] = Float32[getfield(c,key) for w in rows for c in w.clouds]
        end
        path = joinpath(folder,"$k.npz")
        if k==:random
            NPZ.npzwrite(path,columns)
        else
            mktempdir() do tmp
                input = joinpath(tmp,"stage.npz")
                NPZ.npzwrite(input,columns)
                add_issue_column(input,path,getfield.(rows,:issue))
            end
        end
    end
    folder
end
