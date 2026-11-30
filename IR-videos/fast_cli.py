import argparse,json
from retrieval.fast_search import Retriever

def main():
    p=argparse.ArgumentParser(); p.add_argument('--exact-only',action='store_true'); p.add_argument('--warmup',action='store_true'); args=p.parse_args()
    r=Retriever(semantic=not args.exact_only)
    if args.warmup: r.warmup()
    while True:
        try: text=input('Arabic / English text (exit to quit): ')
        except (EOFError,KeyboardInterrupt): break
        if text.strip().lower()=='exit': break
        print(json.dumps(r.lookup(text),ensure_ascii=False,indent=2))
if __name__=='__main__': main()
