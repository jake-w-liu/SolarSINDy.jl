# A valid package manifest establishes internal consistency. Check that
# the same bytes and the calibration belong to the selected training run.
function verify_model_components(dir,z,files)
    for name in MODEL_FILES[2:end]
        bytes2hex(sha256(files[name])) == digest(joinpath(dir,name)) ||
            error("packaged $name differs from the training run")
    end
    fields = SF.read_fields(IOBuffer(files["model.txt"]),"model.txt")
    numbers(name) = SF.field_numbers(fields,name)
    for (key,file) in (("equation","equation"),("second_opinion","second_opinion.txt"))
        numbers(key) == parse.(Float64,split(textfile(dir,file),',')) ||
            error("packaged $key differs from the training run")
    end
    for key in ("probabilities","widening","tail")
        expected = key=="tail" ? [z[key]] : z[key]
        numbers(key) == expected || error("packaged $key differs from the training run")
    end
    split(fields["inputs"],',') == readlines(joinpath(dir,"names.txt")) ||
        error("packaged inputs differ from the training run")
    return nothing
end

# Historical and native packages need not use the same random sampler.
# The row IDs must select distinct held forecasts. Check the complete
# point and all seven quantiles against the recorded stage outputs.
function verification_sample(dir,z,n)
    for name in ("check_rows.i64","check_values.f32")
        islink(joinpath(dir,name)) && error("linked package verification input")
    end
    rows = column(dir,"check_rows.i64",Int64,4000)
    allunique(rows) || error("expected 4000 distinct verification rows")
    offsets = searchsortedfirst.(Ref(z["rows"]),rows)
    all(i -> offsets[i]<=length(z["rows"]) && z["rows"][offsets[i]]==rows[i],eachindex(rows)) ||
        error("verification rows outside the held sample")
    pick = rows .+ 1
    data = reshape(column(dir,"check_values.f32",Float32,64*4000),8,8,:)
    all(isfinite,data) && data[1,:,:] == point_array(dir,n)[:,pick] &&
        data[2:8,:,:] == permutedims(z["q"][offsets,:,:],(3,2,1)) ||
        error("verification data differ from the training run")
    return pick,data
end

function verified_package(dir,folder)
    verify_replay_files(dir)
    saved,_ = training_record(dir)
    inputs = saved["inputs"]["files"]
    archive = ["history.bin"; ["$i.f64" for i in 1:10]]
    shown = ["shown_early.f64","shown_late.f64"]
    realtime = [["$i.f64" for i in 1:8]; "start_values.f32"; "start_rows.f32"; "start_rows.i64"; "start_late.f32"]
    verify_source_group(inputs,STORE,"history.bin",archive,"archive")
    verify_source_group(inputs,SHOWN_STORE,first(shown),shown,"shown")
    verify_source_group(inputs,REALTIME_STORE,"start_values.f32",realtime,"received")
    s = masks_for(dir)
    z = read_ranges(dir,s)
    files,_ = SF.checked_model_files(folder,:error)
    verify_model_components(dir,z,files)
    pick,data = verification_sample(dir,z,s.n)
    return SF.parse_storm_model!(files),pick,data
end
