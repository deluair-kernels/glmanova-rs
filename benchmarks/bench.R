args <- commandArgs(trailingOnly=TRUE)
d <- data.table::fread(args[1])
groups <- split(d$y, 2L*d$a+d$b)
n <- lengths(groups)
de <- sum(n)-length(n)
df <- length(n)/2-1
fit <- function() {
    means <- vapply(groups,mean,0.0)
    mse <- sum((n-1)*vapply(groups,var,0.0))/de
    j <- seq(2,length(n),2)
    delta <- means[j]-means[j-1]
    w <- 1/(1/n[j]+1/n[j-1])
    f <- sum(w*(delta-weighted.mean(delta,w))^2)/df/mse
    c(f,mse,df,de)
}
options(digits=17)
cat(fit(),"\n")
reps <- as.integer(args[3])
for (i in seq_len(as.integer(args[2]))) {
    start <- proc.time()[["elapsed"]]
    for (j in seq_len(reps)) fit()
    cat((proc.time()[["elapsed"]]-start)*1000/reps,"\n")
}
