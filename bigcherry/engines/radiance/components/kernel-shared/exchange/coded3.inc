// Reuse the exact coded implementation and the existing launch
// sequence. Both hops support raw groups. This entry is never chained.
void r4d_ar_coded3(const long* scratch, const long* flags, long local, long local_flags,
                   long seq, long stride, long src, long dst, long elements, long rank,
                   long stream, long drain, long acq, long pub, const int* weights) {
  ar_coded_pieced_launch<3>(scratch, flags, local, local_flags, seq, stride, src, dst,
                             elements, rank, stream, 4L, 1024L, drain, acq, pub,
                             0L, 0L, false, weights, 4L);
}
