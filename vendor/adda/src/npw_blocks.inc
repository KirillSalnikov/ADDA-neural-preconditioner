/* Local D and S blocks on top of the analytical NPW operator.
 * NPWBLK01: 128-byte little-endian header then one record per dipole in
 * global ADDA order. Each MPI rank reads only its contiguous local range.
 * The file has no ABI-dependent struct padding. The lightweight per-row
 * XOR detects accidental damage; this is not an authentication scheme.
 */
#include <limits.h>

#if defined(FFTW3) && !defined(SPARSE)
/* -Ofast includes -ffinite-math-only. Check the IEEE exponent with
 * integer operations even in a release build. */
static bool NPWFinite(const double value)
{
	uint64_t u;
	memcpy(&u,&value,sizeof(u));
	return ((u>>52)&2047U)!=2047U;
}

static bool SameNPWNumber(const double a,const double b)
{
	return NPWFinite(a) && NPWFinite(b) && fabs(a-b)<=1.e-11*(1.+fabs(b));
}
#endif

void PrecondLoadNPWBlocks(const char *filename)
{
#if !defined(FFTW3) || defined(SPARSE)
	LogError(ONE_POS,"-npw_blocks requires a non-sparse FFTW3 build (%s)",filename);
#else
	FILE *f;
	size_t i,j;
	const uint32_t one=1;
	unsigned char header[128];
	uint64_t u[8];
	double a[4];
	off_t length,offset;
	const size_t allocated=local_nvoid_Ndip ? local_nvoid_Ndip : 1;
	if (*(const unsigned char *)&one!=1 || sizeof(double)!=8 || sizeof(doublecomplex)!=16 || sizeof(off_t)<8)
		LogError(ONE_POS,"NPWBLK01 requires a little-endian host, binary64 and 64-bit file offsets");
	if (!use_precond || !precond_npw || precond_npw_learned || surface || Nmat!=1 || anisotropy ||
			PolRelation!=POL_LDR || IntRelation!=G_POINT_DIP || cimag(ref_index[0])!=0.0 ||
			npw_scale!=1.0 || npw_shift!=0.0 || prognosis || nn_blocks!=NULL)
		LogError(ONE_POS,"-npw_blocks needs a real single dielectric, -int poi -pol ldr and explicit unscaled NPW");
	if (allocated>SIZE_MAX/(15*sizeof(doublecomplex)) || nvoid_Ndip>(INT64_MAX-128)/256)
		LogError(ONE_POS,"NPWBLK01 particle too large");
	length=128+((off_t)nvoid_Ndip)*256;
	offset=128+((off_t)local_nvoid_d0)*256;
	f=fopen(filename,"rb");
	if (f==NULL) LogError(ALL_POS,"Cannot open NPWBLK01 file '%s'",filename);
	if (fread(header,1,128,f)!=128 || memcmp(header,"NPWBLK01",8)!=0)
		LogError(ALL_POS,"Invalid NPWBLK01 header in '%s'",filename);
	memcpy(u,header+8,sizeof(u));
	memcpy(a,header+72,sizeof(a));
	if (u[0]!=nvoid_Ndip || u[1]!=(uint64_t)boxX || u[2]!=(uint64_t)boxY || u[3]!=(uint64_t)boxZ ||
			u[4]!=gridX || u[5]!=gridY || u[6]!=gridZ || u[7]!=(uint64_t)precond_npw_window)
		LogError(ALL_POS,"NPWBLK01 mismatch in particle size, FFT grid or window");
	if (!SameNPWNumber(a[0],creal(ref_index[0])) || !SameNPWNumber(a[1],kd) ||
			!SameNPWNumber(a[2],precond_npw_damping) || !SameNPWNumber(a[3],npw_window_shape))
		LogError(ALL_POS,"NPWBLK01 mismatch in n, kd, damping or window shape");
	if (fseeko(f,0,SEEK_END)!=0 || ftello(f)!=length || fseeko(f,offset,SEEK_SET)!=0)
		LogError(ALL_POS,"Wrong NPWBLK01 file size or seek failure");
	nn_blocks=(doublecomplex *)voidVector(15*allocated*sizeof(doublecomplex),ALL_POS,"NPW local D,S");
	for (i=0;i<local_nvoid_Ndip;i++) {
		uint32_t rec[64],check=0;
		double raw[30];
		uint32_t z=(uint32_t)position[3*i+2];
#ifdef PARALLEL
		z+=(uint32_t)local_z0;
#endif
		if (fread(rec,1,sizeof(rec),f)!=sizeof(rec))
			LogError(ALL_POS,"Short NPWBLK01 record at dipole %zu",local_nvoid_d0+i);
		for (j=0;j<64;j++) check^=rec[j];
		if (check!=0 || rec[0]!=position[3*i] || rec[1]!=position[3*i+1] || rec[2]!=z)
			LogError(ALL_POS,"NPWBLK01 coordinate or record checksum mismatch at dipole %zu",local_nvoid_d0+i);
		memcpy(raw,rec+4,sizeof(raw));
		for (j=0;j<30;j++) if (!NPWFinite(raw[j]))
			LogError(ALL_POS,"Nonfinite NPWBLK01 value at dipole %zu",local_nvoid_d0+i);
		for (j=0;j<15;j++) nn_blocks[15*i+j]=raw[2*j]+I*raw[2*j+1];
	}
	fclose(f);
	if (IFROOT) printf("NPWBLK01 loaded for %zu dipoles: (I+D)^T M (I+D)+S\n",nvoid_Ndip);
#endif
}

static void ApplyNPWBlocks(const doublecomplex *in,doublecomplex *out,const size_t n)
{
	if (n!=local_nRows || n!=3*local_nvoid_Ndip) LogError(ALL_POS,"NPWBLK01 vector length mismatch");
	ApplyConvSAI(in,out,n);
#ifndef PARALLEL
	/* Optional numerical regression. Emit the first pair only; never overwrite a file. */
	{
		static bool checked=false;
		if (!checked) {
			const char *probe=getenv("ADDA_NPW_PROBE");
			checked=true;
			if (probe!=NULL && *probe!='\0') {
				FILE *f=fopen(probe,"wbx");
				if (in==out || f==NULL || fwrite(in,sizeof(*in),n,f)!=n || fwrite(out,sizeof(*out),n,f)!=n ||
						fclose(f)!=0) LogError(ONE_POS,"NPWBLK01 probe failed");
			}
		}
	}
#endif
}

static void FreeNPWBlocks(void)
{
	free(nn_blocks);
	nn_blocks=NULL;
}
