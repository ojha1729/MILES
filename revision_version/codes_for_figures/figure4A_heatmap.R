# Figure 4A heatmap, regenerated under the new reporting rule (mean balanced accuracy).
# Same construction as the original figure4.Rmd Figure 4A chunk; only the data source,
# the predictability thresholds (0.65 -> 0.57) and the colour scale (rescaled to the new
# ~0.50-0.67 range) are changed. Saves the same PNG format as the original (width 12, height 9, dpi 1000).

library(dplyr)
library(readxl)
library(reshape2)
library(ggplot2)
library(tidyverse)

# --- paths (edit if your data/output live elsewhere) ---
infile  <- "/home/oabhi/Miscc/BMC Biology Review/MILES_data/named_metab_fitting/rf_rerun/accuracy_df_newrule.xlsx"
outfile <- "/home/oabhi/Miscc/BMC Biology Review/figure_related_revisions/metCTheatmap_with_legend.png"

cell_types <- c("Naive CD4+ T","CD8 T cells","CD16 Mono","Trans B cells","NK","Mature B",
                "CD14 Mono","Mono Progeni","Pre B","HSPC","Pro B","Plasma B","cDC","MEGA",
                "pDC","MSC","Macrophage")

TH <- 0.565   # "0.57" after rounding to two decimals

df <- read_excel(infile)
df <- df %>% filter(confounders < TH)   # drop confounder-predictable metabolites (was < 0.65)
df <- df %>% rename(metab = name)        # the new file already has the 17 cell types named

# rows = cell-type-specific (count == 1) for each cell type, then pan-cell-type (count >= 4)
metab_list_df <- list()
i <- 1
for (ct in cell_types) {
  metab_list_df[[i]] <- df %>% filter(.data[[ct]] >= TH) %>% filter(count == 1) %>%
    select(all_of(c("metab", cell_types)))
  i <- i + 1
}
metab_list_df[[i]] <- df %>% filter(count >= 4) %>% select(all_of(c("metab", cell_types)))

whole_df <- do.call(rbind, metab_list_df)
whole_df_melt <- melt(whole_df)
# clamp at chance so sub-0.5 cells read as the lowest colour
whole_df_melt$value <- ifelse(whole_df_melt$value <= 0.5, 0.5, whole_df_melt$value)
whole_df_melt$order <- seq(1, nrow(whole_df_melt))

p <- ggplot(data = whole_df_melt,
            aes(y = variable, x = fct_reorder(metab, as.integer(order)), fill = value)) +
  geom_tile() +
  scale_fill_gradientn(
    colors = c("white", "lightblue", "blue", "darkblue", "black"),
values = scales::rescale(c(0.5, 0.55, 0.58, 0.62,0.7)),
limits = c(0.5, 0.7),
    oob = scales::squish
  ) +
  theme_classic() +
  theme(panel.grid = element_blank(),
        axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1)) +
  xlab("") + ylab("") +
  theme(axis.text.x = element_blank(),
        axis.text.y = element_text(size = 20, family = "Arial", colour = "black"),
        axis.ticks.x = element_blank(),
        panel.border = element_rect(colour = "black", fill = NA, linewidth = 2),
        legend.position = "bottom",
        legend.text = element_text(size = 8, family = "Arial"),
        legend.title = element_blank())

ggsave(p, filename = outfile, width = 12, height = 9, dpi = 1000)
cat("saved", outfile, "| rows (metabolites):", nrow(whole_df), "\n")
