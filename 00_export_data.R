# 00_export_data.R
# Export kostic_crc (microbiomeMarker) to CSV for the Python classifier.
# Run once. Produces data/kostic_features.csv and data/kostic_metadata.csv.
#
# install.packages("BiocManager"); BiocManager::install("microbiomeMarker")
library(microbiomeMarker)
library(phyloseq)

data(kostic_crc)
ps <- kostic_crc

# Collapse to genus so feature names are interpretable and directly comparable
# to the LEfSe / DESeq2 biomarkers in the 16S repo.
ps <- tax_glom(ps, taxrank = "Genus")

# samples x taxa count matrix (transpose if taxa are stored as rows)
otu <- as(otu_table(ps), "matrix")
if (taxa_are_rows(ps)) otu <- t(otu)
colnames(otu) <- make.unique(as.character(tax_table(ps)[, "Genus"]))

dir.create("data", showWarnings = FALSE)
write.csv(as.data.frame(otu), "data/kostic_features.csv")

meta <- data.frame(sample_id = sample_names(ps),
                   DIAGNOSIS = as.character(sample_data(ps)$DIAGNOSIS),
                   check.names = FALSE)
write.csv(meta, "data/kostic_metadata.csv", row.names = FALSE)

cat("Exported", nrow(otu), "samples x", ncol(otu), "genera to data/.\n")

