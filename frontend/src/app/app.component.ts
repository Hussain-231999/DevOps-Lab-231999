import { HttpClient } from '@angular/common/http';
import { CommonModule } from '@angular/common';
import { Component, OnInit, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';

interface PredictionResponse {
  prediction: string;
  delay_probability: number;
  model: string;
  threshold: number;
}

interface Airline {
  code: string;
  name: string;
}

interface OptionsResponse {
  airlines: Airline[];
  airports: string[];
}

interface Choice {
  value: number;
  label: string;
}

interface FlightForm {
  MONTH: number;
  DAY: number;
  DAY_OF_WEEK: number;
  AIRLINE: string;
  ORIGIN_AIRPORT: string;
  DESTINATION_AIRPORT: string;
  SCHEDULED_TIME: number;
  DISTANCE: number;
  SCHEDULED_DEPARTURE_HOUR: number;
}

type ApiState = 'loading' | 'online' | 'offline';

// The model was trained on 2015 flights, so dates follow the 2015 calendar.
const DATA_YEAR = 2015;

const MONTH_NAMES = [
  'January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December'
];

// Dataset convention: 1 = Monday ... 7 = Sunday.
const WEEKDAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];

function range(start: number, end: number, step = 1): number[] {
  const values: number[] = [];
  for (let value = start; value <= end; value += step) {
    values.push(value);
  }
  return values;
}

function pad(value: number): string {
  return value.toString().padStart(2, '0');
}

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css'
})
export class AppComponent implements OnInit {
  private readonly http = inject(HttpClient);
  readonly apiUrl = 'http://localhost:5000';
  readonly dataYear = DATA_YEAR;

  readonly months: Choice[] = MONTH_NAMES.map((label, index) => ({ value: index + 1, label }));
  readonly weekdays: Choice[] = WEEKDAY_NAMES.map((label, index) => ({ value: index + 1, label }));
  readonly hours: Choice[] = range(0, 23).map((hour) => ({
    value: hour,
    label: `${pad(hour)}:00 – ${pad(hour)}:59`
  }));
  readonly durations: Choice[] = range(30, 720, 5).map((minutes) => ({
    value: minutes,
    label: `${Math.floor(minutes / 60)}h ${pad(minutes % 60)}m · ${minutes} min`
  }));
  readonly distances: Choice[] = range(25, 5000, 25).map((miles) => ({
    value: miles,
    label: `${miles.toLocaleString('en-US')} mi`
  }));
  days: Choice[] = [];

  airlines: Airline[] = [];
  airports: string[] = [];
  apiState: ApiState = 'loading';

  readonly form: FlightForm = {
    MONTH: 6,
    DAY: 15,
    DAY_OF_WEEK: 1,
    AIRLINE: 'AA',
    ORIGIN_AIRPORT: 'LAX',
    DESTINATION_AIRPORT: 'JFK',
    SCHEDULED_TIME: 300,
    DISTANCE: 2475,
    SCHEDULED_DEPARTURE_HOUR: 8
  };

  result: PredictionResponse | null = null;
  error = '';
  loading = false;

  ngOnInit(): void {
    this.onDateChange();
    this.loadOptions();
  }

  get sameAirport(): boolean {
    return this.form.ORIGIN_AIRPORT === this.form.DESTINATION_AIRPORT;
  }

  get airlineName(): string {
    return this.airlines.find((airline) => airline.code === this.form.AIRLINE)?.name ?? this.form.AIRLINE;
  }

  get dateLabel(): string {
    const weekday = WEEKDAY_NAMES[this.form.DAY_OF_WEEK - 1];
    return `${weekday}, ${MONTH_NAMES[this.form.MONTH - 1]} ${this.form.DAY}`;
  }

  loadOptions(): void {
    this.apiState = 'loading';
    this.http.get<OptionsResponse>(`${this.apiUrl}/options`).subscribe({
      next: (options) => {
        this.airlines = options.airlines;
        this.airports = options.airports;
        this.apiState = 'online';
      },
      error: () => {
        this.apiState = 'offline';
      }
    });
  }

  onDateChange(): void {
    const daysInMonth = new Date(DATA_YEAR, this.form.MONTH, 0).getDate();
    this.days = range(1, daysInMonth).map((day) => ({ value: day, label: day.toString() }));
    this.form.DAY = Math.min(this.form.DAY, daysInMonth);
    const jsWeekday = new Date(DATA_YEAR, this.form.MONTH - 1, this.form.DAY).getDay();
    this.form.DAY_OF_WEEK = ((jsWeekday + 6) % 7) + 1;
    this.clearResult();
  }

  swapAirports(): void {
    [this.form.ORIGIN_AIRPORT, this.form.DESTINATION_AIRPORT] =
      [this.form.DESTINATION_AIRPORT, this.form.ORIGIN_AIRPORT];
    this.clearResult();
  }

  clearResult(): void {
    this.result = null;
    this.error = '';
  }

  ringOffset(probability: number): number {
    const circumference = 2 * Math.PI * 52;
    return circumference * (1 - probability);
  }

  predict(): void {
    this.loading = true;
    this.clearResult();
    this.http.post<PredictionResponse>(`${this.apiUrl}/predict`, this.form).subscribe({
      next: (result) => {
        this.result = result;
        this.loading = false;
      },
      error: (response: { status?: number; error?: { error?: string } }) => {
        this.error = response.status === 0
          ? 'Cannot reach the prediction API. Make sure Flask is running on port 5000.'
          : response.error?.error ?? 'The prediction request failed.';
        this.loading = false;
      }
    });
  }
}
