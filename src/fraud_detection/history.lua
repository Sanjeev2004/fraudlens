-- Keys are exclusively owned by one replay session. Check every input before writing.
local signature, tick, amount, deadline = ARGV[1], tonumber(ARGV[2]), tonumber(ARGV[3]), tonumber(ARGV[4])
if tonumber(redis.call('TIME')[1]) >= deadline then return redis.error_reply('SESSION_EXPIRED') end
local cached = redis.call('GET',KEYS[1])
if cached then
    if string.sub(cached,1,64) ~= signature then return redis.error_reply('EVENT_CONFLICT') end
    return string.sub(cached,65)
end
local states = {}
for i=2,5 do
    local raw = redis.call('GET',KEYS[i])
    local s = raw and cjson.decode(raw) or {n=0,sum=0,m2=0,unique=0,buckets={}}
    if s.tick and s.tick > tick then return redis.error_reply('LATE_EVENT') end
    if s.tick ~= tick then
        local count, spend = 0,0
        for k,b in pairs(s.buckets) do
            if tonumber(k) < tick-7 then s.buckets[k]=nil
            else count=count+b[1]; spend=spend+b[2] end
        end
        s.prior={n=s.n,sum=s.sum,m2=s.m2,gap=s.tick and tick-s.tick or cjson.null,
                 recent=count,spend=spend,unique=s.unique}
        s.tick=tick
    end
    states[i]=s
end
local result=cjson.encode({states[2].prior,states[3].prior,states[4].prior,states[5].prior})
if states[4].n==0 then states[3].unique=states[3].unique+1 end
local writes={KEYS[1],signature..result}
for i=2,5 do
    local s=states[i]
    if s.sum+amount > 90071992547409 then return redis.error_reply('TOTAL_OVERFLOW') end
    local delta=amount-s.sum/math.max(1,s.n)
    s.n=s.n+1
    s.sum=s.sum+amount
    s.m2=s.m2+delta*(amount-s.sum/s.n)
    if i<=3 then
        local b=s.buckets[ARGV[2]] or {0,0}
        s.buckets[ARGV[2]]={b[1]+1,b[2]+amount}
    end
    table.insert(writes,KEYS[i])
    table.insert(writes,cjson.encode(s))
end
redis.call('MSET',unpack(writes))
for i=1,5 do redis.call('EXPIREAT',KEYS[i],deadline) end
return result
