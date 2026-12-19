export interface Category {
  id: string;
  label: string;
  /** Base risk of the category: card-not-present electronics is riskier than a pharmacy. */
  risk: number;
  merchants: string[];
}

export const CATEGORIES: Category[] = [
  { id: 'electronics', label: 'Electronics', risk: 0.62, merchants: ['Volt & Co', 'Nordic Audio', 'Pixel Depot', 'Circuit Yard'] },
  { id: 'digital', label: 'Digital goods', risk: 0.71, merchants: ['Keyvault Games', 'Streamline Pass', 'Nimbus Cloud', 'ByteBazaar'] },
  { id: 'travel', label: 'Travel', risk: 0.48, merchants: ['Skyline Air', 'Harbor Hotels', 'Rail Express', 'Atlas Rentals'] },
  { id: 'fuel', label: 'Fuel', risk: 0.34, merchants: ['Petro 24', 'GreenPump', 'Highway Fuel'] },
  { id: 'grocery', label: 'Grocery', risk: 0.12, merchants: ['Fresh Lane', 'Corner Market', 'Daily Basket'] },
  { id: 'pharmacy', label: 'Pharmacy', risk: 0.09, merchants: ['Care Chemist', 'MediPoint'] },
];
