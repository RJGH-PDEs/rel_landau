import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(7,7.4)); t=np.linspace(0,2*np.pi,400)
ax.fill(np.cos(t),np.sin(t),color='#f3f3f3'); ax.plot(np.cos(t),np.sin(t),color='#888',lw=1.2)
ax.plot([0,0],[-1,1],'--',color='#aaa',lw=1)
a=np.deg2rad(np.arange(0,360,30)); e=np.c_[np.sin(a),np.cos(a)]; z=np.array([0,1.]); Y=e@z
s=.5
for v,c,l in ((Y[:,None]*e,'#c0392b','Y e  (along e)'),(z-Y[:,None]*e,'#1f5fa8','∇$_S$Y  (along the surface)')):
    k=np.linalg.norm(v,axis=1)>1e-9
    ax.quiver(*e[k].T,*(s*v[k]).T,color=c,angles='xy',scale_units='xy',scale=1,width=.007,label=l,zorder=3)
ax.plot(*e.T,'o',color='k',ms=4,zorder=4)
ax.text(.05,1.52,'north pole, Y = 1',ha='left',va='center'); ax.text(0,-1.12,'south pole, Y = −1',ha='center',va='center')
ax.text(.93,0,'equator, Y = 0',ha='right',va='center')
ax.set(xlim=(-1.5,1.5),ylim=(-1.25,1.65),aspect='equal',title='Slice of the sphere through the poles, Y = e · z'); ax.axis('off')
ax.legend(loc='center',bbox_to_anchor=(.5,.6),frameon=True)
fig.savefig(sys.argv[1],dpi=130,bbox_inches='tight')
