# Invented inputs shared by supplementary diagnostic tests.
function diagnostic_rows(rows;tail=0.,v=0,dir="run",period=18)
    n = length(rows)
    level(k) = k%period==0 ? -140. : -10.
    y = [level(i+h-1) for h in 1:7,i in rows]
    point = [y;minimum(y;dims=1)]
    q = [point[h,i]+k for k in -3.:3.,h in 1:8,i in 1:n]
    nominal = copy(q[:,1:7,:])
    train = BitVector((1:120).<=20)
    s = (;n=120,train,issue=60 .* (1:120),kind=zeros(Int,120),view=fill(v,120),
          spec=Dict("leave_out"=>-100))
    return (;dir,s,view=v,r=collect(rows),mode=:default,issue=60 .* rows,kind=zeros(Int,n),
             full=collect(1:n),nominal,gap=fill(.01,7,n),tail,level=level.(rows.-1),
             last_level=level.(rows.-1),ages=fill((5,5,5,0),n),arrived=60 .* rows,
             driver=zeros(n),pressure=zeros(n),speed=fill(400.,n),error_sd=zeros(n),
             point,equation=fill(-15.,7,n),refs=fill(-10.,7,4,n),q,y,wind=fill(8.,n),
             years=1995:1995)
end
