"""Run once from the docread folder:  python patch_progress.py
Adds live progress (every 100 steps, with images/sec) and --steps (max steps per 'epoch')."""
import pathlib
p = pathlib.Path("recognizer/train.py"); s = p.read_text()
if "--steps" not in s:
    def rep(a, b):
        global s
        assert a in s, f"pattern not found: {a[:50]}"
        s = s.replace(a, b, 1)
    rep('    a = ap.parse_args()',
        '    ap.add_argument("--steps", type=int, default=1500, help="max training steps per epoch")\n    a = ap.parse_args()')
    rep("total_steps=a.epochs * len(dl))", "total_steps=a.epochs * min(len(dl), a.steps))")
    rep("        for x, tg, lens, _ in dl:\n", "        spe = min(len(dl), a.steps)\n        for step, (x, tg, lens, _) in enumerate(dl, 1):\n")
    rep("            tot += loss.item()\n",
        "            tot += loss.item()\n"
        "            if step % 100 == 0:\n"
        "                print(f'  step {step}/{spe} loss {tot/step:.3f} {step*a.bs/(time.time()-t0):.0f} img/s', flush=True)\n"
        "            if step >= spe:\n"
        "                break\n")
    rep("loss {tot/len(dl):.3f}", "loss {tot/spe:.3f}")
    p.write_text(s)
print("patched")