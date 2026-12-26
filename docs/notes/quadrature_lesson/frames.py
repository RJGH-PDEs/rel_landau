"""The three directions at e and at e' (lesson.tex, Section "The five numbers"): python3 frames.py frames.png"""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['mathtext.fontset'] = 'cm'
RED, BLUE, GREEN = '#c0392b', '#1f5fa8', '#2e8b57'
al = np.deg2rad(50); c, s = np.cos(al), np.sin(al)
e, n = np.array([1., 0]), np.array([0, 1.]); ep, t = c * e + s * n, c * n - s * e
fig, ax = plt.subplots(figsize=(6.4, 6)); a = np.linspace(-.35, np.pi / 2 + .25, 300)
ax.fill(np.r_[0, np.cos(a)], np.r_[0, np.sin(a)], color='#f3f3f3'); ax.plot(np.cos(a), np.sin(a), color='#888', lw=1.2)
for p in (e, ep): ax.plot([0, p[0]], [0, p[1]], '--', color='#aaa', lw=1)
b = np.linspace(0, al, 60); ax.plot(.22 * np.cos(b), .22 * np.sin(b), color='#555', lw=1)
ax.text(.28 * np.cos(al / 2), .28 * np.sin(al / 2), r'$\alpha$', fontsize=17, ha='center', va='center')
ax.plot(0, 0, 'o', color='k', ms=3); ax.text(-.03, -.05, 'center', ha='right', va='center', fontsize=10, color='#555')
q = .42
for p, out, along, lo, la, name, dh in ((e, e, n, r'$\mathbf{e}$', r'$\mathbf{n}$', 'output point', (-.06, -.09)),
                                        (ep, ep, t, r"$\mathbf{e}'$", r'$\mathbf{t}$', 'input point', (-.02, -.13))):
    for v, col, lab in ((out, RED, lo), (along, BLUE, la)):
        ax.quiver(*p, *(q * v), color=col, angles='xy', scale_units='xy', scale=1, width=.009, zorder=3)
        ax.text(*(p + (q + .07) * v), lab, color=col, fontsize=19, ha='center', va='center')
    ax.plot(*p, 'o', ms=13, mfc='white', mec=GREEN, mew=2, zorder=4); ax.plot(*p, 'o', ms=4, color=GREEN, zorder=5)   # h, out of the page
    ax.text(*(p + dh), r'$\mathbf{h}$', color=GREEN, fontsize=19, ha='center', va='center', zorder=6)
ax.text(1.09, -.13, 'output point', fontsize=11, ha='left', va='center'); ax.text(*(ep + [.1, -.02]), 'input point', fontsize=11, ha='left', va='center')
ax.legend(handles=[plt.Line2D([], [], color=RED, lw=4, label='outward'), plt.Line2D([], [], color=BLUE, lw=4, label='along the surface'),
                   plt.Line2D([], [], ls='', marker='o', ms=11, mfc='white', mec=GREEN, mew=2, label='sideways (out of the page)')],
          loc='upper center', bbox_to_anchor=(.5, .06), ncol=3, frameon=False, fontsize=11, columnspacing=1.2, handletextpad=.5)
ax.set(xlim=(-.55, 1.62), ylim=(-.42, 1.3), aspect='equal'); ax.axis('off')
fig.savefig(sys.argv[1], dpi=130, bbox_inches='tight')
