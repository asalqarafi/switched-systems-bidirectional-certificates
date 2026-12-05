import json, glob, sys
R = [json.loads(l) for f in glob.glob(sys.argv[1] + '/exp07/*.jsonl') for l in open(f)]
print("pairs", len(R))
for K in (1, 2, 4, 8):
    ok = [r for r in R if r[f'free{K}'] > 1e-6]
    gt = [r for r in ok if r[f'cvx{K}'] > r[f'free{K}'] * (1 + 1e-6)]
    lt = [r for r in ok if r[f'cvx{K}'] < r[f'free{K}'] * (1 - 1e-6)]
    mx = max(ok, key=lambda r: r[f'cvx{K}'] / r[f'free{K}'])
    print(f"K={K}: n={len(ok)} cvx>free(1e-6)={len(gt)} cvx<free(1e-6)={len(lt)} max ratio={mx[f'cvx{K}']/mx[f'free{K}']:.6f}", mx.get('A'), mx.get('B'))
