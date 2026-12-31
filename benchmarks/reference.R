con <- file("target/inputs.bin", "rb")
dims <- readBin(con, "integer", n=2, size=8, endian="little")
k <- readBin(con, "double", endian="little")
n <- dims[1]
p <- dims[2]
d <- matrix(readBin(con,"double",n=n*p,endian="little"),p,n,byrow=TRUE)
b <- matrix(readBin(con,"double",n=n*p,endian="little"),p,n,byrow=TRUE)
close(con)
smooth_panel <- function(d,b,k) {
  n <- ncol(d)
  m <- v <- matrix(0,nrow(d),n)
  v[,1] <- 1/d[,1]
  m[,1] <- b[,1]*v[,1]
  k2 <- k*k
  for (j in 2:n) {
    v[,j] <- 1/(d[,j]-k2*v[,j-1L])
    m[,j] <- (b[,j]+k*m[,j-1L])*v[,j]
  }
  for (j in (n-1L):1L) {
    a <- k*v[,j]
    m[,j] <- m[,j]+a*m[,j+1L]
    v[,j] <- v[,j]+a*a*v[,j+1L]
  }
  list(m,v)
}
for (i in 1:12) {
  start <- Sys.time()
  result <- smooth_panel(d,b,k)
  elapsed <- as.numeric(difftime(Sys.time(),start,units="secs"))
  if (i>3) cat(sprintf("%.0f\n",elapsed*1e9))
}
writeBin(c(t(result[[1]]),t(result[[2]])), "target/r.bin",endian="little")
