export interface ShrimpAsset {
  id: string;
  src: string;
  title: string;
  species: string;
  category: "macro" | "aquaculture" | "microscopic" | "specimen" | "habitat";
  caption: string;
  license: string;
}

export const SHRIMP_IMAGE_LIBRARY: ShrimpAsset[] = [
  {
    id: "macro-translucent",
    src: "/images/shrimp/shrimp-macro-1.jpg",
    title: "Translucent Ovigerous Caridean Shrimp",
    species: "Caridina multidentata",
    category: "macro",
    caption: "Translucent carapace and internal anatomy in clear aquaculture water — demonstrating low-contrast detection conditions.",
    license: "Wikimedia Commons CC BY-SA",
  },
  {
    id: "palaemon-underwater",
    src: "/images/shrimp/shrimp-palaemon-elegans-6.jpg",
    title: "Live Translucent Rockpool Shrimp",
    species: "Palaemon elegans",
    category: "habitat",
    caption: "Top-down translucent body over textured substrate illustrating background camouflage challenges.",
    license: "Wikimedia Commons CC BY-SA 4.0",
  },
  {
    id: "vannamei-cluster",
    src: "/images/shrimp/shrimp-vannamei-1.jpg",
    title: "Pacific Whiteleg Shrimp Batch",
    species: "Litopenaeus vannamei",
    category: "aquaculture",
    caption: "High-density aquaculture harvest tray showing overlapping shrimp bodies and antennae.",
    license: "Wikimedia Commons CC BY-SA 4.0",
  },
  {
    id: "larva-microscope",
    src: "/images/shrimp/shrimp-larva-2.jpg",
    title: "Microscopic Crustacean Larva (Zoea Stage)",
    species: "Decapoda larva",
    category: "microscopic",
    caption: "High-magnification larval morphology highlighting small-object eye, rostrum, and appendage structures.",
    license: "Wikimedia Commons CC BY-SA 4.0",
  },
  {
    id: "macro-tiger",
    src: "/images/shrimp/shrimp-macro-2.jpg",
    title: "Banded Macro Shrimp Specimen",
    species: "Caridina cantonensis",
    category: "macro",
    caption: "Close-up macro specimen showing fine rostrum, compound eye, and abdominal segmentation.",
    license: "Wikimedia Commons CC BY-SA",
  },
  {
    id: "vannamei-specimen",
    src: "/images/shrimp/shrimp-vannamei-2.jpg",
    title: "Whiteleg Shrimp Reference Specimen",
    species: "Litopenaeus vannamei",
    category: "specimen",
    caption: "Reference zoological specimen of Litopenaeus vannamei, the primary global aquaculture species.",
    license: "Wikimedia Commons CC BY-SA 4.0",
  },
  {
    id: "palaemon-substrate",
    src: "/images/shrimp/shrimp-underwater-4.jpg",
    title: "Camouflaged Coastal Shrimp",
    species: "Palaemon elegans",
    category: "habitat",
    caption: "Natural aquatic camouflage requiring Dual Spatial-Channel attention to separate specimen from seabed.",
    license: "Wikimedia Commons CC BY-SA 4.0",
  },
  {
    id: "aquaculture-facility",
    src: "/images/shrimp/shrimp-pond-6.jpg",
    title: "Commercial Aquaculture Operations",
    species: "Aquaculture Facility",
    category: "aquaculture",
    caption: "Large-scale aquaculture cages and production infrastructure served by automated stocking estimation.",
    license: "Wikimedia Commons CC BY-SA 4.0",
  },
];
