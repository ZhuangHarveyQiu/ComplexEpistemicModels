# Optional archival R specification; not executed for this release.
# Run from supplementary/; original saved output is in data/original_brms_*.csv.
library(brms)
d <- read.csv("data/choices.csv")
d$id <- factor(d$participant)
d$item <- factor(d$item)
for (task in c("single", "double")) {
  z <- d[d$task == task, , drop=FALSE]
  z$condition <- factor(z$condition, levels=if(task=="single") c("high","low") else c("highlow","lowhigh"))
  fit <- brm(choice ~ 1 + condition + (1+condition|id) + (1+condition|item), data=z,
             family=bernoulli(link="logit"), iter=5000, control=list(adapt_delta=.99), seed=123)
  print(summary(fit))
  saveRDS(fit, paste0("models/optional_original_brms_",task,".rds"))
}
