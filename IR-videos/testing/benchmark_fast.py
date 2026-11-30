import argparse,statistics,time
from retrieval.fast_search import Retriever
p=argparse.ArgumentParser();p.add_argument('--semantic',action='store_true');p.add_argument('--runs',type=int,default=100);args=p.parse_args()
t=time.perf_counter();r=Retriever(semantic=args.semantic);print('Index startup ms:',round((time.perf_counter()-t)*1000,3))
queries=['book','water','ice cream','كتاب سيارة تفاحة','unknown_noor_word']
if args.semantic:
    t=time.perf_counter();r.warmup();print('Model/embedding warmup ms:',round((time.perf_counter()-t)*1000,3))
for q in queries:
    r.clear_cache(); first=r.lookup(q); samples=[r.lookup(q)['retrieval_ms'] for _ in range(max(1,args.runs))]; ordered=sorted(samples)
    print(q, 'status:',first['status'],'first_ms:',first['retrieval_ms'],'warm_p50_ms:',statistics.median(samples),'warm_p95_ms:',ordered[max(0,(95*len(ordered)+99)//100-1)])
