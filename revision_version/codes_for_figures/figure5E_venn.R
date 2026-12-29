# Figure 5E Venn for CD14 monocytes, KL-4: updated sets.
# Predictable = significantly predictable from CD14 Mono (empirical p < 0.05) and not significantly predictable from confounders (p >= 0.05): 109
# DA = KL-4-associated metabolites (nominal p < 0.05): 54 ; overlap = 13 (hypergeometric p = 0.0035, N = 1000)
suppressMessages(library(VennDiagram)); library(grid)
futile.logger::flog.threshold(futile.logger::ERROR, name = "VennDiagramLogger")
outfile <- "/home/oabhi/Miscc/BMC Biology Review/figure_related_revisions/figure5E_venn_CD14_KL4.png"
png(outfile, width = 1000, height = 1000, res = 100)
grid.newpage()
v <- draw.pairwise.venn(area1 = 109, area2 = 54, cross.area = 13,
  category = c("Predictable", "DA"), lwd = 2, lty = "blank",
  fill = c("#A8DDB5", "#F4A6A6"), alpha = 0.75, cex = 5, fontfamily = "sans",
  cat.cex = 0.01, cat.pos = c(-10, 10), cat.dist = c(0.055, 0.055),
  ind = TRUE, scaled = TRUE)
grid.draw(v); dev.off()
cat("saved", outfile, "\n")
