/* Weighted local blocks. Fused into scatter and gather for both full-grid
 * and distributed transforms. The same D appears on the two sides. */
static doublecomplex *nn_blocks=NULL;

static inline void LocalRight(const size_t i,const doublecomplex *in,doublecomplex *grid,const size_t stride)
{
	const doublecomplex *d=nn_blocks+15*i;
	const doublecomplex x=in[3*i],y=in[3*i+1],z=in[3*i+2];
	grid[0]       =x+d[0]*x+d[1]*y+d[2]*z;
	grid[stride]  =y+d[3]*x+d[4]*y+d[5]*z;
	grid[2*stride]=z+d[6]*x+d[7]*y+d[8]*z;
}

static inline void LocalLeft(const size_t i,const doublecomplex *in,const doublecomplex *grid,const size_t stride,
	const double scale,doublecomplex *out)
{
	const doublecomplex *d=nn_blocks+15*i,*s=d+9;
	const doublecomplex x=in[3*i],y=in[3*i+1],z=in[3*i+2];
	const doublecomplex u=grid[0]*scale,v=grid[stride]*scale,w=grid[2*stride]*scale;
	/* Ordinary transpose, never conjugate. S storage xx,yy,zz,xy,xz,yz. */
	out[3*i]  =u+d[0]*u+d[3]*v+d[6]*w+s[0]*x+s[3]*y+s[4]*z;
	out[3*i+1]=v+d[1]*u+d[4]*v+d[7]*w+s[3]*x+s[1]*y+s[5]*z;
	out[3*i+2]=w+d[2]*u+d[5]*v+d[8]*w+s[4]*x+s[5]*y+s[2]*z;
}

/* The analytical inverse symbol is symmetric. Stream the six unique
 * components once into three accumulators. Preserve generic mode-4 files
 * (which may be nonsymmetric) on the original code path. */
static inline void NPWProduct(const doublecomplex * restrict p,const doublecomplex * restrict v,
	doublecomplex * restrict result,const size_t n)
{
	size_t i;
	for (i=0;i<n;i++) {
		const doublecomplex x=v[i],y=v[i+n],z=v[i+2*n];
		const doublecomplex a=p[i],b=p[n+i],c=p[2*n+i],d=p[4*n+i],e=p[5*n+i],f=p[8*n+i];
		result[i]    =a*x+b*y+c*z;
		result[i+n]  =b*x+d*y+e*z;
		result[i+2*n]=c*x+e*y+f*z;
	}
}
