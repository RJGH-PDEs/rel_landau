import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# polynomial Y and its gradient in space; the surface gradient is the tangent part
H=[('l = 1, m = 0',lambda x,y,z:z,lambda x,y,z:(0*x,0*x,1+0*x)),
   ('l = 2, m = 0',lambda x,y,z:(3*z*z-1)/2,lambda x,y,z:(0*x,0*x,3*z)),
   ('l = 2, m = 2',lambda x,y,z:x*x-y*y,lambda x,y,z:(2*x,-2*y,0*x))]
az,el=np.deg2rad(25),np.deg2rad(25)
d=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])   # towards the viewer
h=np.array([-np.sin(az),np.cos(az),0]); u=np.cross(d,h)
g=np.linspace(-1,1,401); A,B=np.meshgrid(g,g); R=A*A+B*B; C=np.sqrt(np.clip(1-R,0,None))
S=A[...,None]*h+B[...,None]*u+C[...,None]*d
pts=[]
for th in np.arange(15,180,25):
    n=max(4,int(round(15*np.sin(np.deg2rad(th)))))
    for p in 2*np.pi*(np.arange(n)+.5)/n+az:
        t=np.deg2rad(th); pts.append([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)])
e=np.array(pts); e=e[e@d>.12]
fig,axs=plt.subplots(3,3,figsize=(11,11.6))
for row,(name,Y,G) in zip(axs,H):
    y=Y(*e.T); gr=np.stack(G(*e.T),-1); gs=gr-(gr*e).sum(1)[:,None]*e
    F=[(y[:,None]*e,'#b3261e','red:  Y e'),(gs,'#174f9c','blue:  ∇$_S$Y'),(np.cross(e,gs),'#1b7a3d','sideways:  e × ∇$_S$Y')]
    im=np.ma.array(Y(*np.moveaxis(S,-1,0)),mask=R>1)
    for ax,(v,c,t) in zip(row,F):
        ax.imshow(im,extent=(-1,1,-1,1),origin='lower',cmap='PuOr_r',vmin=-1.6,vmax=1.6,alpha=.75)
        k=np.linalg.norm(v,axis=1)>.03; f=.38/np.linalg.norm(v,axis=1).max()
        ax.quiver(e[k]@h,e[k]@u,f*v[k]@h,f*v[k]@u,color=c,angles='xy',scale_units='xy',scale=1,width=.009,zorder=3)
        ax.plot(e@h,e@u,'k.',ms=3,zorder=4)
        ax.set(xlim=(-1.35,1.35),ylim=(-1.35,1.35)); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
        if row is axs[0]: ax.set_title(t,fontsize=14,color=c)
    row[0].set_ylabel(name,fontsize=14)
fig.suptitle('Front half of the sphere, north pole tilted to the viewer. Colour: Y (orange > 0, purple < 0)',y=.955)
fig.subplots_adjust(wspace=.02,hspace=.02); fig.savefig(sys.argv[1],dpi=110,bbox_inches='tight')
