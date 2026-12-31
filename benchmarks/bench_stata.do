clear all
set more off
args input batches reps
import delimited using "`input'", clear asdouble
file open out using "stata.txt", write replace
file write out "Stata " (c(stata_version)) " " (c(flavor)) " " (c(born_date)) _n
quietly anova y a##b
quietly testparm i.a#i.b
file write out %24.17g (r(F)) " " %24.17g (e(rss)/e(df_r)) " " (r(df)) " " (e(df_r)) _n
if `batches' > 0 {
    forvalues i = 1/`batches' {
        timer clear 1
        timer on 1
        forvalues j = 1/`reps' {
            quietly anova y a##b
            quietly testparm i.a#i.b
        }
        timer off 1
        quietly timer list 1
        file write out %24.17g (1000*r(t1)/`reps') _n
    }
}
file close out
exit, clear
