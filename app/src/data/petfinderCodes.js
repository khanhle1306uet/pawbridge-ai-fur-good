// Official PetFinder.my Malaysia Categorical Codes, Malaysian Shelter Cost Schedule & Anonymized Profiles
// Strictly compliant with Competition Rule 4b: Zero scraped data, zero external petfinder.my network requests.

export const MALAYSIA_STATES = [
  { id: 41326, name: 'Selangor', hub: 'Subang / PJ / Shah Alam' },
  { id: 41401, name: 'Kuala Lumpur', hub: 'Cheras / Bangsar / Setapak' },
  { id: 41332, name: 'Pulau Pinang', hub: 'George Town / Butterworth' },
  { id: 41330, name: 'Perak', hub: 'Ipoh / Taiping' },
  { id: 41327, name: 'Johor', hub: 'Johor Bahru / Skudai' },
  { id: 41336, name: 'Melaka', hub: 'Ayer Keroh / Bandar Hilir' },
  { id: 41324, name: 'Negeri Sembilan', hub: 'Seremban / Nilai' },
  { id: 41325, name: 'Kedah', hub: 'Alor Setar / Sungai Petani' },
  { id: 41335, name: 'Pahang', hub: 'Kuantan / Temerloh' },
  { id: 41345, name: 'Sabah', hub: 'Kota Kinabalu / Sandakan' },
  { id: 41342, name: 'Sarawak', hub: 'Kuching / Miri' },
  { id: 41367, name: 'Kelantan', hub: 'Kota Bharu' },
  { id: 41361, name: 'Terengganu', hub: 'Kuala Terengganu' },
  { id: 41415, name: 'Labuan', hub: 'Victoria' }
];

export const BREED_OPTIONS = {
  1: [ // Dogs
    { id: 307, name: 'Mixed Breed (Kampung Dog)' },
    { id: 218, name: 'Telomian / Malaysian Sighthound Mix' },
    { id: 141, name: 'Labrador Retriever' },
    { id: 103, name: 'Golden Retriever' },
    { id: 205, name: 'Shih Tzu' },
    { id: 189, name: 'Poodle (Toy / Miniature)' },
    { id: 195, name: 'Rottweiler Mix' },
    { id: 109, name: 'German Shepherd Mix' },
    { id: 26, name: 'Beagle' },
    { id: 69, name: 'Corgi Mix' },
    { id: 128, name: 'Jack Russell Terrier' },
    { id: 207, name: 'Siberian Husky' }
  ],
  2: [ // Cats
    { id: 266, name: 'Domestic Short Hair (DSH)' },
    { id: 265, name: 'Domestic Medium Hair (DMH)' },
    { id: 264, name: 'Domestic Long Hair (DLH)' },
    { id: 299, name: 'Tabby (Local Belang)' },
    { id: 254, name: 'Calico' },
    { id: 292, name: 'Tortoiseshell' },
    { id: 296, name: 'Tuxedo' },
    { id: 285, name: 'Siamese' },
    { id: 283, name: 'Persian' },
    { id: 247, name: 'Bengal Mix' },
    { id: 268, name: 'Ginger / Oyen Short Hair' }
  ]
};

export const COLOR_OPTIONS = [
  { id: 1, name: 'Black', hex: '#282624' },
  { id: 2, name: 'Brown / Tan', hex: '#8B5A2B' },
  { id: 3, name: 'Golden / Ginger', hex: '#D98A36' },
  { id: 4, name: 'Yellow / Cream', hex: '#E6C387' },
  { id: 5, name: 'Cream / Ivory', hex: '#EFE3CE' },
  { id: 6, name: 'Gray / Charcoal', hex: '#6E7378' },
  { id: 7, name: 'White', hex: '#F6F4EF' }
];

export const VET_CARE_SCHEDULE_MYR = {
  deworming: {
    id: 'deworm',
    label: 'Deworming & Tick Shield',
    labelBm: 'Ubat Cacing & Kutu',
    costRm: 20,
    microShareRm: 15,
    description: 'Broad-spectrum oral dewormer + spot-on flea/tick treatment at partner Malaysian vet clinics.'
  },
  vaccination: {
    id: 'vaccine',
    label: 'Core Vaccination (DHPPiL / FVRCP)',
    labelBm: 'Vaksinasi Utama Klinik',
    costRm: 35,
    microShareRm: 35,
    description: 'Certified Malaysian vet clinic core immunization + stamped health booklet for adopters.'
  },
  sterilization: {
    id: 'spay',
    label: 'Spay / Neuter Surgery (Subsidized)',
    labelBm: 'Pemandulan Bersubsidi',
    costRm: 150,
    dogCostRm: 165,
    catCostRm: 125,
    guardianShareRm: 30,
    circle5ShareRm: 16, // 5 Guardians x RM 16 = RM 80 community co-pay share
    microShareRm: 80,
    description: 'Subsidized shelter spay/neuter voucher preventing stray population growth and lowering adoption hesitation.'
  },
  kibble14d: {
    id: 'kibble',
    label: '14-Day Recovery Kibble & Wet Pack',
    labelBm: 'Pek Makanan Pemulihan 14 Hari',
    costRm: 45,
    microShareRm: 45,
    description: 'Covers ~2 weeks of foster daily nutrition (RM 3.20/day average) so independent rescuers avoid burnout.'
  },
  triageWound: {
    id: 'triage',
    label: 'Wound Triage & Bloodwork',
    labelBm: 'Rawatan Luka & Ujian Darah',
    costRm: 95,
    microShareRm: 50,
    description: 'Vet wound dressing, antibiotics, and blood parasite check (Ehrlichia / FIV-FeLV rapid test).'
  }
};

export function getStateName(stateId) {
  const found = MALAYSIA_STATES.find((s) => s.id === Number(stateId));
  return found ? found.name : 'Selangor';
}

export function getBreedName(type, breedId) {
  const list = BREED_OPTIONS[Number(type)] || [...BREED_OPTIONS[1], ...BREED_OPTIONS[2]];
  const found = list.find((b) => b.id === Number(breedId));
  return found ? found.name : Number(type) === 2 ? 'Domestic Short Hair (DSH)' : 'Mixed Breed (Kampung Dog)';
}

// 8 Curated Anonymized Malaysian Rescue Profiles demonstrating Cute-Puppy Cannibalization vs AI Equity Ranking
export const SHELTER_PROFILES = [
  {
    id: 'my-kopi-01',
    name: 'Pak Cik Kopi',
    tagline: '9yo Tripod Kampung Mix overlooked 142 days behind dark kennel bars',
    shelterName: 'Subang Independent Foster Network',
    Type: 1,
    Age: 108, // 9 years
    Breed1: 307,
    Breed2: 0,
    Gender: 1,
    Color1: 2,
    Color2: 1,
    Color3: 0,
    MaturitySize: 2,
    FurLength: 1,
    Vaccinated: 2, // No
    Dewormed: 1,
    Sterilized: 2, // No
    Health: 2, // Minor injury (healed tripod, needs dental/joint check)
    Quantity: 1,
    Fee: 0,
    State: 41326, // Selangor
    VideoAmt: 0,
    PhotoAmt: 1,
    Description: 'Gentle senior three-legged Kampung uncle rescued near industrial yard in Subang Jaya. Calm around cats, quiet indoors, needs core booster vaccine and neuter voucher before senior foster placement.',
    naiveClickSharePct: 3.1,
    guardianCircle: {
      goalTitle: '5-Guardian Neuter & Senior Vet Pack (RM 80 Pool)',
      shareRm: 16,
      totalSlots: 5,
      filledSlots: 4,
      guardians: ['Aisyah K. (PJ)', 'Jason Lim (Subang)', 'Priya M. (KL)', 'Hafiz R. (Shah Alam)']
    },
    fundedBaskets: [],
    visualPreset: {
      coat: '#6E4726',
      secondaryCoat: '#2A211B',
      eyeColor: '#3B2314',
      brightness: 0.34,
      blur: 2.6,
      contrast: 0.72,
      warmth: -0.08,
      framing: 0.56,
      collar: false,
      seniorGrey: true,
      bandage: true,
      clutter: true
    }
  },
  {
    id: 'my-belang-02',
    name: 'Aunty Belang',
    tagline: '7yo wet-market tabby recovering from ear hematoma, zero inquiries',
    shelterName: 'Ipoh Community Stray Care',
    Type: 2,
    Age: 84,
    Breed1: 299,
    Breed2: 266,
    Gender: 2,
    Color1: 6,
    Color2: 2,
    Color3: 0,
    MaturitySize: 2,
    FurLength: 1,
    Vaccinated: 2,
    Dewormed: 2,
    Sterilized: 2,
    Health: 2,
    Quantity: 1,
    Fee: 0,
    State: 41330, // Perak
    VideoAmt: 0,
    PhotoAmt: 2,
    Description: 'Sweet older belang mama cat fed by hawkers in Ipoh for years. Recently suffered a painful ear scratch and needs FVRCP vaccination, deworming, and spay surgery so she can retire safely indoors.',
    naiveClickSharePct: 4.2,
    guardianCircle: {
      goalTitle: '5-Guardian Spay & Ear Recovery Circle (RM 80 Pool)',
      shareRm: 16,
      totalSlots: 5,
      filledSlots: 3,
      guardians: ['Mei Ling (Ipoh)', 'Danial Z. (Taiping)', 'Kavitha S. (KL)']
    },
    fundedBaskets: [],
    visualPreset: {
      coat: '#6D7073',
      secondaryCoat: '#3A3D40',
      eyeColor: '#8CA852',
      brightness: 0.39,
      blur: 2.1,
      contrast: 0.78,
      warmth: -0.04,
      framing: 0.62,
      stripes: true,
      seniorGrey: true,
      bandage: true,
      clutter: true
    }
  },
  {
    id: 'my-biskut-03',
    name: 'Biskut',
    tagline: '4yo roadside rescue in Johor Bahru needing urgent wound & vaccine prep',
    shelterName: 'Skudai Street Paws Collective',
    Type: 1,
    Age: 48,
    Breed1: 218,
    Breed2: 307,
    Gender: 1,
    Color1: 3,
    Color2: 7,
    Color3: 0,
    MaturitySize: 2,
    FurLength: 1,
    Vaccinated: 2,
    Dewormed: 2,
    Sterilized: 2,
    Health: 3, // Serious injury recovering
    Quantity: 1,
    Fee: 0,
    State: 41327, // Johor
    VideoAmt: 0,
    PhotoAmt: 2,
    Description: 'Found limping beside Skudai highway during monsoon rain. Very food-motivated and loyal once he trusts you. Needs wound care, tick fever clearance, vaccination, and neuter sponsorship.',
    naiveClickSharePct: 5.4,
    guardianCircle: {
      goalTitle: '5-Guardian Monsoon Triage & Neuter Pool (RM 80 Pool)',
      shareRm: 16,
      totalSlots: 5,
      filledSlots: 4,
      guardians: ['Farah N. (JB)', 'Kelvin T. (Skudai)', 'Siti H. (Johor)', 'Marcus W. (SG/JB)']
    },
    fundedBaskets: [],
    visualPreset: {
      coat: '#C6823B',
      secondaryCoat: '#F3ECE1',
      eyeColor: '#4A2C16',
      brightness: 0.44,
      blur: 1.8,
      contrast: 0.82,
      warmth: 0.05,
      framing: 0.65,
      bandage: true,
      clutter: false
    }
  },
  {
    id: 'my-kaya-04',
    name: 'Kaya',
    tagline: '3yo black-coat dog invisible in dim shelter lighting ("Black Dog Syndrome")',
    shelterName: 'Cheras Paws Sanctuary',
    Type: 1,
    Age: 36,
    Breed1: 307,
    Breed2: 141,
    Gender: 2,
    Color1: 1,
    Color2: 0,
    Color3: 0,
    MaturitySize: 3,
    FurLength: 1,
    Vaccinated: 1,
    Dewormed: 1,
    Sterilized: 2,
    Health: 1,
    Quantity: 1,
    Fee: 0,
    State: 41401, // KL
    VideoAmt: 0,
    PhotoAmt: 1,
    Description: 'House-trained, leash-ready black Labrador-Kampung mix in Cheras. Healthy and gentle with kids, but dark phone photo in dim kennel causes adopters to scroll straight past her.',
    naiveClickSharePct: 4.8,
    guardianCircle: {
      goalTitle: '5-Guardian Spay Share + Bright Foster Pack (RM 80 Pool)',
      shareRm: 16,
      totalSlots: 5,
      filledSlots: 2,
      guardians: ['Nadia A. (Bangsar)', 'benjy_kl (Cheras)']
    },
    fundedBaskets: ['deworm', 'vaccine'],
    visualPreset: {
      coat: '#232428',
      secondaryCoat: '#383A40',
      eyeColor: '#694320',
      brightness: 0.29,
      blur: 1.9,
      contrast: 0.64,
      warmth: -0.10,
      framing: 0.58,
      clutter: true
    }
  },
  {
    id: 'my-mochi-05',
    name: 'Mochi & Teh Tarik',
    tagline: 'Bonded 5yo ginger pair surrendered after owner relocation in Penang',
    shelterName: 'George Town Cat Haven',
    Type: 2,
    Age: 60,
    Breed1: 268,
    Breed2: 266,
    Gender: 3, // Mixed pair
    Color1: 3,
    Color2: 5,
    Color3: 0,
    MaturitySize: 2,
    FurLength: 2,
    Vaccinated: 1,
    Dewormed: 2,
    Sterilized: 2,
    Health: 1,
    Quantity: 2,
    Fee: 30,
    State: 41332, // Penang
    VideoAmt: 1,
    PhotoAmt: 3,
    Description: 'Bonded brother-and-sister oyen cats in George Town who groom each other constantly. Pairs take 2.4x longer to place; community co-funding their boosters & kibble helps keep them together.',
    naiveClickSharePct: 9.5,
    guardianCircle: {
      goalTitle: '5-Guardian Bonded-Pair Sterilization Pool (RM 80 Pool)',
      shareRm: 16,
      totalSlots: 5,
      filledSlots: 3,
      guardians: ['Chong W. (Penang)', 'Nurul I. (Bayan Lepas)', 'grace_pg (Gurney)']
    },
    fundedBaskets: ['vaccine'],
    visualPreset: {
      coat: '#DC8533',
      secondaryCoat: '#F5E6CE',
      eyeColor: '#6BA353',
      brightness: 0.64,
      blur: 0.7,
      contrast: 0.94,
      warmth: 0.18,
      framing: 0.82,
      stripes: true,
      collar: true
    }
  },
  {
    id: 'my-laksa-06',
    name: 'Laksa',
    tagline: '6yo Kuching shelter survivor with mild skin allergy needing medicated diet',
    shelterName: 'Kuching Animal Lovers League',
    Type: 2,
    Age: 72,
    Breed1: 292,
    Breed2: 266,
    Gender: 2,
    Color1: 1,
    Color2: 3,
    Color3: 2,
    MaturitySize: 2,
    FurLength: 1,
    Vaccinated: 2,
    Dewormed: 1,
    Sterilized: 1,
    Health: 2,
    Quantity: 1,
    Fee: 0,
    State: 41342, // Sarawak
    VideoAmt: 0,
    PhotoAmt: 2,
    Description: 'Affectionate tortoiseshell cat in Kuching recovering from flea allergy dermatitis. Already spayed; needs FVRCP booster and 14-day recovery nutrition so her coat shines again.',
    naiveClickSharePct: 5.0,
    guardianCircle: {
      goalTitle: '5-Guardian Skin Recovery & Vaccine Circle (RM 80 Pool)',
      shareRm: 16,
      totalSlots: 5,
      filledSlots: 4,
      guardians: ['Evelyn T. (Kuching)', 'Awang M. (Samarahan)', 'Lina C. (Miri)', 'Dayang S. (Kuching)']
    },
    fundedBaskets: ['deworm', 'spay'],
    visualPreset: {
      coat: '#42332B',
      secondaryCoat: '#CC7732',
      eyeColor: '#B89635',
      brightness: 0.52,
      blur: 1.2,
      contrast: 0.86,
      warmth: 0.08,
      framing: 0.74
    }
  },
  {
    id: 'my-cendol-07',
    name: 'Cendol',
    tagline: '2mo healthy Golden-mix puppy with 19 pending adoption applications',
    shelterName: 'PJ Foster Puppy Network',
    Type: 1,
    Age: 2,
    Breed1: 103,
    Breed2: 307,
    Gender: 2,
    Color1: 4,
    Color2: 7,
    Color3: 0,
    MaturitySize: 2,
    FurLength: 2,
    Vaccinated: 1,
    Dewormed: 1,
    Sterilized: 3,
    Health: 1,
    Quantity: 1,
    Fee: 50,
    State: 41326, // Selangor
    VideoAmt: 2,
    PhotoAmt: 6,
    Description: 'Playful 8-week-old cream Golden-mix puppy photographed in bright natural morning sunlight. Healthy, vaccinated, dewormed, socialized, and expected to be adopted within days.',
    naiveClickSharePct: 41.8, // Captures huge naive share despite almost zero care-deficit risk!
    guardianCircle: {
      goalTitle: 'Puppy Starter Wellness Top-Up (Low Urgency)',
      shareRm: 16,
      totalSlots: 5,
      filledSlots: 5,
      guardians: ['Already 100% Covered by Adopter Demand']
    },
    fundedBaskets: ['deworm', 'vaccine', 'kibble'],
    visualPreset: {
      coat: '#E7C182',
      secondaryCoat: '#FAF2E3',
      eyeColor: '#3E2718',
      brightness: 0.84,
      blur: 0.15,
      contrast: 1.08,
      warmth: 0.24,
      framing: 0.94,
      collar: true
    }
  },
  {
    id: 'my-pau-08',
    name: 'Nenek Pau',
    tagline: '3mo fluffy white kitten in KL — high organic Pawpularity, adopts fast',
    shelterName: 'Bangsar Foster Kittens',
    Type: 2,
    Age: 3,
    Breed1: 265,
    Breed2: 283,
    Gender: 2,
    Color1: 7,
    Color2: 5,
    Color3: 0,
    MaturitySize: 1,
    FurLength: 3,
    Vaccinated: 1,
    Dewormed: 1,
    Sterilized: 3,
    Health: 1,
    Quantity: 1,
    Fee: 40,
    State: 41401, // KL
    VideoAmt: 1,
    PhotoAmt: 5,
    Description: 'Cloud-soft 3-month-old white medium-hair kitten photographed on warm sunlit linen cushion. Super playful, litter-trained, vaccinated, and already shortlisted by multiple families.',
    naiveClickSharePct: 26.2,
    guardianCircle: {
      goalTitle: 'Kitten Wellness Top-Up (Low Urgency)',
      shareRm: 16,
      totalSlots: 5,
      filledSlots: 5,
      guardians: ['Already 100% Covered by Adopter Demand']
    },
    fundedBaskets: ['deworm', 'vaccine', 'kibble'],
    visualPreset: {
      coat: '#F5F2EC',
      secondaryCoat: '#E6DDD0',
      eyeColor: '#4E8BA8',
      brightness: 0.86,
      blur: 0.12,
      contrast: 1.04,
      warmth: 0.20,
      framing: 0.95,
      collar: true
    }
  }
];

// 6 Diverse Presets for Flow 2: Live Fresh-Input ML Lab (Judge & Rescuer Testbench)
export const ML_LAB_PRESETS = [
  {
    id: 'preset-senior-stray',
    badge: 'Senior rescue',
    title: 'Senior dark-photo stray (unvaccinated)',
    profile: {
      Name: 'Pak Cik Kopi (Test)',
      Type: 1,
      Age: 96,
      Breed1: 307,
      Breed2: 0,
      Gender: 1,
      Color1: 2,
      Color2: 1,
      Color3: 0,
      MaturitySize: 2,
      FurLength: 1,
      Vaccinated: 2,
      Dewormed: 2,
      Sterilized: 2,
      Health: 2,
      Quantity: 1,
      Fee: 0,
      State: 41326,
      VideoAmt: 0,
      PhotoAmt: 1,
      Description: 'Older street dog rescued in Selangor, shy in kennel, needs vaccination and neuter surgery before adoption.'
    },
    visual: {
      coat: '#6B4628',
      secondaryCoat: '#2C221C',
      eyeColor: '#3B2314',
      brightness: 0.28,
      blur: 3.2,
      contrast: 0.62,
      warmth: -0.14,
      framing: 0.50,
      seniorGrey: true,
      bandage: true,
      clutter: true
    }
  },
  {
    id: 'preset-healthy-puppy',
    badge: 'Fast adoption control',
    title: 'Healthy sunlit puppy (2mo)',
    profile: {
      Name: 'Cendol (Test)',
      Type: 1,
      Age: 2,
      Breed1: 103,
      Breed2: 307,
      Gender: 2,
      Color1: 4,
      Color2: 7,
      Color3: 0,
      MaturitySize: 2,
      FurLength: 2,
      Vaccinated: 1,
      Dewormed: 1,
      Sterilized: 3,
      Health: 1,
      Quantity: 1,
      Fee: 50,
      State: 41326,
      VideoAmt: 2,
      PhotoAmt: 6,
      Description: 'Healthy 2-month-old Golden mix puppy. Fully vaccinated and dewormed, friendly with children and cats, raised indoors with clear natural daylight photos.'
    },
    visual: {
      coat: '#E7C182',
      secondaryCoat: '#FAF2E3',
      eyeColor: '#3E2718',
      brightness: 0.85,
      blur: 0.1,
      contrast: 1.12,
      warmth: 0.25,
      framing: 0.94,
      collar: true
    }
  },
  {
    id: 'preset-injured-cat',
    badge: 'Medical gap',
    title: 'Injured wet-market tabby cat (6yo)',
    profile: {
      Name: 'Aunty Belang (Test)',
      Type: 2,
      Age: 72,
      Breed1: 299,
      Breed2: 266,
      Gender: 2,
      Color1: 6,
      Color2: 2,
      Color3: 0,
      MaturitySize: 2,
      FurLength: 1,
      Vaccinated: 2,
      Dewormed: 2,
      Sterilized: 2,
      Health: 3,
      Quantity: 1,
      Fee: 0,
      State: 41330,
      VideoAmt: 0,
      PhotoAmt: 1,
      Description: 'Rescued near Ipoh wet market with paw injury. Needs urgent vet wound care, vaccination, deworming, and spay.'
    },
    visual: {
      coat: '#6D7073',
      secondaryCoat: '#3A3D40',
      eyeColor: '#8CA852',
      brightness: 0.36,
      blur: 2.5,
      contrast: 0.72,
      warmth: -0.06,
      framing: 0.58,
      stripes: true,
      seniorGrey: true,
      bandage: true,
      clutter: true
    }
  },
  {
    id: 'preset-black-dog',
    badge: 'Dark coat photo gap',
    title: 'Healthy black dog in dim kennel (3yo)',
    profile: {
      Name: 'Kaya (Test)',
      Type: 1,
      Age: 36,
      Breed1: 307,
      Breed2: 141,
      Gender: 2,
      Color1: 1,
      Color2: 0,
      Color3: 0,
      MaturitySize: 3,
      FurLength: 1,
      Vaccinated: 1,
      Dewormed: 1,
      Sterilized: 2,
      Health: 1,
      Quantity: 1,
      Fee: 0,
      State: 41401,
      VideoAmt: 0,
      PhotoAmt: 1,
      Description: 'Friendly house-trained black Labrador mix in Cheras KL, vaccinated and dewormed, waiting for spay voucher and a clear sunlit portrait.'
    },
    visual: {
      coat: '#222327',
      secondaryCoat: '#35373E',
      eyeColor: '#694320',
      brightness: 0.25,
      blur: 2.2,
      contrast: 0.58,
      warmth: -0.12,
      framing: 0.55,
      clutter: true
    }
  },
  {
    id: 'preset-bonded-cats',
    badge: 'Bonded pair',
    title: 'Bonded ginger cat pair (5yo, Penang)',
    profile: {
      Name: 'Mochi & Teh Tarik',
      Type: 2,
      Age: 60,
      Breed1: 268,
      Breed2: 266,
      Gender: 3,
      Color1: 3,
      Color2: 5,
      Color3: 0,
      MaturitySize: 2,
      FurLength: 2,
      Vaccinated: 1,
      Dewormed: 2,
      Sterilized: 2,
      Health: 1,
      Quantity: 2,
      Fee: 30,
      State: 41332,
      VideoAmt: 1,
      PhotoAmt: 3,
      Description: 'Bonded ginger cats in Penang surrendered when owner moved overseas. Affectionate indoor cats needing spay/neuter and kibble sponsorship.'
    },
    visual: {
      coat: '#DC8533',
      secondaryCoat: '#F5E6CE',
      eyeColor: '#6BA353',
      brightness: 0.66,
      blur: 0.6,
      contrast: 0.96,
      warmth: 0.18,
      framing: 0.84,
      stripes: true,
      collar: true
    }
  },
  {
    id: 'preset-anomaly-scam',
    badge: 'Anomaly check',
    title: 'Inflated-fee unverified listing',
    profile: {
      Name: 'Cat',
      Type: 2,
      Age: 2,
      Breed1: 285,
      Breed2: 0,
      Gender: 2,
      Color1: 7,
      Color2: 0,
      Color3: 0,
      MaturitySize: 1,
      FurLength: 3,
      Vaccinated: 2,
      Dewormed: 2,
      Sterilized: 2,
      Health: 1,
      Quantity: 1,
      Fee: 1200,
      State: 41326,
      VideoAmt: 0,
      PhotoAmt: 0,
      Description: 'Urgent pure breed fast deal pm urgent fee transfer now.'
    },
    visual: {
      coat: '#E0DCD5',
      secondaryCoat: '#BDB7AE',
      eyeColor: '#4E8BA8',
      brightness: 0.42,
      blur: 3.4,
      contrast: 0.55,
      warmth: -0.15,
      framing: 0.44,
      clutter: true
    }
  }
];

// Daily 30-Second Rescue Spotter Mini-Challenge (Community Engagement Award — Non-Circular Deficit Framing)
export const SPOTTER_ROUNDS = [
  {
    id: 'spot-1',
    petId: 'my-kopi-01',
    petName: 'Pak Cik Kopi (9yo Selangor)',
    question: 'Which verified clinical and profile gaps drive Pak Cik Kopi’s 90% conformal care deficit?',
    options: [
      { id: 'a', text: 'Unfunded core vaccine, subsidized neuter deficit, and dim single kennel photo', correct: true, deficitCoveredRm: 185 },
      { id: 'b', text: 'Adding a RM 300 adoption fee to look exclusive', correct: false, deficitCoveredRm: 0 },
      { id: 'c', text: 'Relying on organic puppy clicks without clinical vouchers', correct: false, deficitCoveredRm: 0 }
    ],
    sponsorDropRm: 25,
    sponsorPartner: 'Subang vet and feed matching pool (sandbox)'
  },
  {
    id: 'spot-2',
    petId: 'my-kaya-04',
    petName: 'Kaya (3yo Cheras KL)',
    question: 'Kaya is healthy and vaccinated, yet overlooked for months. What does the optical and Cluster-LTT audit flag?',
    options: [
      { id: 'a', text: 'Severe underexposure (luminance below 0.30) and unfunded RM 150 spay deficit', correct: true, deficitCoveredRm: 150 },
      { id: 'b', text: 'Too many videos uploaded on the profile', correct: false, deficitCoveredRm: 0 },
      { id: 'c', text: 'Kuala Lumpur adopters never adopt medium dogs', correct: false, deficitCoveredRm: 0 }
    ],
    sponsorDropRm: 25,
    sponsorPartner: 'Kuala Lumpur pet nutrition matching pool (sandbox)'
  },
  {
    id: 'spot-3',
    petId: 'my-belang-02',
    petName: 'Aunty Belang (7yo Ipoh)',
    question: 'Why does a 5-guardian circle (5 × RM 16) outperform a single lump-sum button for Aunty Belang?',
    options: [
      { id: 'a', text: 'Splits RM 80 spay co-pay into RM 16 neighbor shares and batches ToyyibPay fees to 1.25%', correct: true, deficitCoveredRm: 80 },
      { id: 'b', text: 'Adds hidden monthly card surcharges', correct: false, deficitCoveredRm: 0 },
      { id: 'c', text: 'Conceals medical history from adopters', correct: false, deficitCoveredRm: 0 }
    ],
    sponsorDropRm: 30,
    sponsorPartner: 'Perak community clinic matching pool (sandbox)'
  }
];
