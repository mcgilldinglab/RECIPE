# T18 (28 Nov, user: Figure 2 in the style of the original figure riboseq_figure2.pdf): RRHO map of the known-protein model with the
# orientation of the original figure (NC at the origin of both axes, KD at the far end), exported as a matrix for the Python figure.
# Same computation as r2c2_rrho_user_oldppi_nbsl10_h12m2.R (Bioconductor RRHO, two-sided, measured MS limma vs median-aligned prediction limma,
# non-finite cells set to the largest finite value, permutation P of the maximum with pvalRRHO), except that both lists are ranked by limma
# logFC (KD - NC) in INCREASING order, i.e. from the NC-up end, as in the original figure.
# Usage: Rscript rrho_hypermat_oldorient.R OUT_DIR LIMMA_DIR MEDIANALIGNED_DIR [N_PERM] [MODEL_TAG (default B_fig2; Fig. 3: A_fig3)]
suppressPackageStartupMessages(library(RRHO))
a <- commandArgs(trailingOnly = TRUE); out <- a[1]; L <- a[2]; M <- a[3]; nperm <- if (length(a) > 3) as.integer(a[4]) else 100
tag <- if (length(a) > 4) a[5] else "B_fig2"
dir.create(out, showWarnings = FALSE, recursive = TRUE); rows <- list()
for (sp in c("human", "mouse")) {
  meas <- read.csv(file.path(L, paste0(sp, "_limma_measured.csv")), row.names = 1)
  pred <- read.csv(file.path(M, paste0(sp, "_limma_", tag, "_medianaligned.csv")), row.names = 1)[rownames(meas), ]
  b <- meas[order(meas$logFC, decreasing = FALSE), ]; p <- pred[order(pred$logFC, decreasing = FALSE), ]
  set.seed(1)
  rr <- RRHO(data.frame(Gene = rownames(b), logFC = b$logFC), data.frame(Gene = rownames(p), logFC = p$logFC), alternative = "two.sided")
  h <- rr$hypermat; fin <- h[is.finite(h)]; nonfin <- sum(!is.finite(h))
  h[is.infinite(h) & h > 0] <- max(fin); h[is.infinite(h) & h < 0] <- min(fin); h[is.na(h)] <- 0
  write.csv(h, file.path(out, paste0(sp, "_rrho_hypermat_NCorigin.csv")), row.names = FALSE)
  pv <- if (nperm > 0) tryCatch(pvalRRHO(rr, replications = nperm)$pval, error = function(e) NA) else NA
  w <- which(h == max(h), arr.ind = TRUE)[1, ]
  rows[[sp]] <- data.frame(species = sp, n = nrow(meas), stepsize = rr$stepsize, grid = nrow(h), min = min(h), max = max(h),
                           max_at_top_measured_from_NC = (w[1] - 1) * rr$stepsize, max_at_top_predicted_from_NC = (w[2] - 1) * rr$stepsize,
                           n_nonfinite = nonfin, perm_P_max = pv, n_perm = nperm, orientation = "ranked by logFC (KD - NC) increasing: NC end at origin")
  print(rows[[sp]])
}
write.csv(do.call(rbind, rows), file.path(out, "rrho_oldorient_stats.csv"), row.names = FALSE)
