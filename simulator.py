import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
import pandas as pd
import os


def load_and_process_f1_data(folder_path):
    """Load F1 data and process it to calculate driver performance metrics"""

    print(f"Loading data from: {folder_path}")

    # Dictionary to store dataframes
    data = {}

    # Load all CSV files
    for file in os.listdir(folder_path):
        if file.endswith(".csv"):
            file_path = os.path.join(folder_path, file)
            try:
                df = pd.read_csv(file_path)
                filename = file.replace('.csv', '')
                data[filename] = df
                print(f"✓ Loaded {file}: {len(df)} rows, columns: {list(df.columns)}")
            except Exception as e:
                print(f"✗ Error loading {file}: {e}")

    return data


def calculate_driver_probabilities(data):
    """Calculate driver performance probabilities from historical data"""

    # Check what data we have
    required_files = ['results', 'drivers', 'races']
    missing_files = [f for f in required_files if f not in data]

    if missing_files:
        print(f"Missing required files: {missing_files}")
        return None

    results_df = data['results'].copy()
    drivers_df = data['drivers'].copy()
    races_df = data['races'].copy()

    print(f"Processing {len(results_df)} race results for {len(drivers_df)} drivers")

    # Get recent seasons (last 3 years for better current form)
    if 'year' in races_df.columns:
        recent_year = races_df['year'].max()
        recent_years = [recent_year, recent_year - 1, recent_year - 2]
        recent_races = races_df[races_df['year'].isin(recent_years)]
        if not recent_races.empty:
            recent_race_ids = recent_races['raceId'].tolist()
            results_df = results_df[results_df['raceId'].isin(recent_race_ids)]
            print(f"Using data from years: {sorted(recent_years)}")

    # Merge results with driver names
    results_with_names = results_df.merge(
        drivers_df[['driverId', 'surname', 'forename']],
        on='driverId',
        how='left'
    )
    results_with_names['driver_name'] = (
            results_with_names['forename'] + ' ' + results_with_names['surname']
    )

    # Get constructor info if available
    if 'constructors' in data:
        constructors_df = data['constructors']
        results_with_names = results_with_names.merge(
            constructors_df[['constructorId', 'name']].rename(columns={'name': 'constructor_name'}),
            on='constructorId',
            how='left'
        )
    else:
        results_with_names['constructor_name'] = 'Unknown'

    # Calculate performance metrics for each driver
    driver_metrics = {}

    for driver in results_with_names['driver_name'].unique():
        if pd.isna(driver):
            continue

        driver_results = results_with_names[results_with_names['driver_name'] == driver]

        if len(driver_results) < 5:  # Need minimum races for reliable stats
            continue

        # Get positions (handle different column names)
        if 'positionOrder' in driver_results.columns:
            positions = driver_results['positionOrder'].fillna(25)
        elif 'position' in driver_results.columns:
            positions = pd.to_numeric(driver_results['position'], errors='coerce').fillna(25)
        else:
            print(f"Warning: No position column found for {driver}")
            continue

        # Calculate position probabilities
        total_races = len(positions)
        position_probs = []

        # P1 to P5 probabilities
        for pos in range(1, 6):
            prob = len(positions[positions == pos]) / total_races
            position_probs.append(prob)

        # DNF probability (position > 20 or NaN)
        dnf_prob = len(positions[positions > 20]) / total_races
        position_probs.append(dnf_prob)

        # Ensure probabilities sum to 1
        total_prob = sum(position_probs)
        if total_prob == 0:
            # Default probabilities if no valid data
            position_probs = [0.05, 0.05, 0.05, 0.05, 0.05, 0.75]
        else:
            position_probs = [p / total_prob for p in position_probs]

        # Calculate qualifying probabilities (simpler distribution)
        quali_probs = [p * 0.8 for p in position_probs[:5]]  # Remove DNF, redistribute
        quali_total = sum(quali_probs)
        if quali_total > 0:
            quali_probs = [p / quali_total for p in quali_probs]
        else:
            quali_probs = [0.2, 0.2, 0.2, 0.2, 0.2]

        # Sprint probabilities (similar to race but slightly different)
        sprint_probs = position_probs.copy()

        # Get current championship points
        current_points = 0
        if 'driver_standings' in data:
            standings = data['driver_standings']
            if 'driverId' in standings.columns and 'points' in standings.columns:
                driver_id = driver_results['driverId'].iloc[0]
                driver_standings = standings[standings['driverId'] == driver_id]
                if not driver_standings.empty:
                    current_points = driver_standings['points'].max()  # Get latest points

        # Get constructor info
        constructor = driver_results['constructor_name'].mode().iloc[0] if not driver_results[
            'constructor_name'].empty else 'Unknown'
        constructor_points = current_points  # Simplified - in reality would sum team drivers

        # Calculate average lap time and pit stops (use defaults if not available)
        avg_lap_time = 90.0  # Default lap time in seconds
        num_pit_stops = 2.0  # Default pit stops

        if 'lap_times' in data and 'milliseconds' in data['lap_times'].columns:
            driver_id = driver_results['driverId'].iloc[0]
            lap_data = data['lap_times'][data['lap_times']['driverId'] == driver_id]
            if not lap_data.empty:
                avg_lap_time = lap_data['milliseconds'].mean() / 1000.0

        if 'pit_stops' in data:
            driver_id = driver_results['driverId'].iloc[0]
            pit_data = data['pit_stops'][data['pit_stops']['driverId'] == driver_id]
            if not pit_data.empty:
                num_pit_stops = len(pit_data) / len(driver_results)  # Avg per race

        driver_metrics[driver] = {
            'Points': current_points,
            'Constructor_Points': constructor_points,
            'Constructor': constructor,
            'Avg_Lap_time': avg_lap_time,
            'Num_Pit_Stops': num_pit_stops,
            'P1_Prob': position_probs[0],
            'P2_Prob': position_probs[1],
            'P3_Prob': position_probs[2],
            'P4_Prob': position_probs[3],
            'P5_Prob': position_probs[4],
            'DNF': position_probs[5],
            'Quali_P1_Prob': quali_probs[0],
            'Quali_P2_Prob': quali_probs[1],
            'Quali_P3_Prob': quali_probs[2],
            'Quali_P4_Prob': quali_probs[3],
            'Quali_P5_Prob': quali_probs[4],
            'Spring_P1_Prob': sprint_probs[0],
            'Spring_P2_Prob': sprint_probs[1],
            'Spring_P3_Prob': sprint_probs[2],
            'Spring_P4_Prob': sprint_probs[3],
            'Spring_P5_Prob': sprint_probs[4],
            'Spring_DNF_Prob': sprint_probs[5],
            'races_analyzed': total_races
        }

    print(f"✓ Calculated metrics for {len(driver_metrics)} drivers")
    return driver_metrics


def run_monte_carlo_simulation(driver_metrics):
    """Run the Monte Carlo simulation with calculated driver metrics"""

    # Create a dataframe from driver metrics (to match original code structure)
    combined_df = pd.DataFrame.from_dict(driver_metrics, orient='index').reset_index()
    combined_df.rename(columns={'index': 'Driver'}, inplace=True)

    print(f"Running simulation for {len(combined_df)} drivers")

    # Extract data (matching your original code structure)
    current_points = dict(zip(combined_df['Driver'], combined_df['Points']))
    constructor_points = dict(zip(combined_df['Driver'], combined_df['Constructor_Points']))

    driver_probs = {
        row['Driver']: [
            row['P1_Prob'], row['P2_Prob'], row['P3_Prob'],
            row['P4_Prob'], row['P5_Prob'], row['DNF']
        ]
        for _, row in combined_df.iterrows()
    }

    quali_probs = {
        row['Driver']: [
            row['Quali_P1_Prob'], row['Quali_P2_Prob'], row['Quali_P3_Prob'],
            row['Quali_P4_Prob'], row['Quali_P5_Prob']
        ]
        for _, row in combined_df.iterrows()
    }

    sprint_probs = {
        row['Driver']: [
            row['Spring_P1_Prob'], row['Spring_P2_Prob'], row['Spring_P3_Prob'],
            row['Spring_P4_Prob'], row['Spring_P5_Prob'], row['Spring_DNF_Prob']
        ]
        for _, row in combined_df.iterrows()
    }

    driver_teams = dict(zip(combined_df['Driver'], combined_df['Constructor']))
    driver_lap_times = dict(zip(combined_df['Driver'], combined_df['Avg_Lap_time']))
    driver_pit_stops = dict(zip(combined_df['Driver'], combined_df['Num_Pit_Stops']))

    # Monte Carlo simulation parameters
    f1_points = [25, 18, 15, 12, 10]
    sprint_points = [8, 7, 6, 5, 4]
    num_simulations = 10000
    remaining_races = 10  # Adjust based on how many races are left in season
    sprint_races = 3  # Adjust based on remaining sprint races
    drivers = list(current_points.keys())
    championship_wins = defaultdict(int)
    constructor_wins = defaultdict(int)

    # Performance multipliers
    max_constructor_points = max(constructor_points.values(), default=1)
    constructor_multipliers = {
        driver: constructor_points[driver] / max_constructor_points
        for driver in constructor_points
    }

    min_lap_time = min(driver_lap_times.values(), default=1)
    lap_time_multipliers = {
        driver: min_lap_time / driver_lap_times[driver]
        for driver in driver_lap_times
    }

    max_pit_stops = max(driver_pit_stops.values(), default=1)
    pit_stop_penalties = {
        driver: 1 + 0.1 * (driver_pit_stops[driver] / max_pit_stops)
        for driver in drivers
    }

    print(f"Running {num_simulations} simulations...")

    # Run simulation
    for sim in range(num_simulations):
        if sim % 1000 == 0:
            print(f"  Simulation {sim}/{num_simulations}")

        sim_points = current_points.copy()
        sim_constructor_points = defaultdict(int)

        # Initialize constructor points
        for driver, team in driver_teams.items():
            sim_constructor_points[team] += constructor_points.get(driver, 0)

        for race in range(remaining_races):
            # Simulate qualifying
            quali_outcome = []
            for driver in drivers:
                quali_pos = np.random.choice(range(5), p=quali_probs[driver])
                quali_outcome.append((driver, quali_pos))
            quali_outcome = sorted(quali_outcome, key=lambda x: x[1])

            # Adjust race probabilities
            adjusted_probs = {}
            for driver in drivers:
                base_probs = np.array(driver_probs[driver])

                # Get qualifying position
                quali_pos = next(pos for d, pos in quali_outcome if d == driver)
                quali_boost = 0.1 * (5 - quali_pos)

                # Apply multipliers
                base_probs[:5] *= (1 + quali_boost)
                base_probs[:5] *= constructor_multipliers[driver]
                base_probs[:5] *= lap_time_multipliers[driver]
                base_probs[5] *= pit_stop_penalties[driver]

                # Normalize
                base_probs /= base_probs.sum()
                adjusted_probs[driver] = base_probs

            # Simulate race
            race_outcome = []
            for driver in drivers:
                position = np.random.choice(range(6), p=adjusted_probs[driver])
                race_outcome.append((driver, position))

            race_outcome = sorted([res for res in race_outcome if res[1] < 5],
                                  key=lambda x: x[1])

            # Award points
            for idx, (driver, pos_idx) in enumerate(race_outcome[:5]):
                sim_points[driver] += f1_points[pos_idx]
                sim_constructor_points[driver_teams[driver]] += f1_points[pos_idx]

            # Sprint race
            if race < sprint_races:
                sprint_outcome = []
                for driver in drivers:
                    position = np.random.choice(range(6), p=sprint_probs[driver])
                    sprint_outcome.append((driver, position))

                sprint_outcome = sorted([res for res in sprint_outcome if res[1] < 5],
                                        key=lambda x: x[1])

                for idx, (driver, pos_idx) in enumerate(sprint_outcome[:5]):
                    sim_points[driver] += sprint_points[pos_idx]
                    sim_constructor_points[driver_teams[driver]] += sprint_points[pos_idx]

        # Determine winners
        if sim_points:
            winner = max(sim_points, key=sim_points.get)
            championship_wins[winner] += 1

        if sim_constructor_points:
            constructor_winner = max(sim_constructor_points, key=sim_constructor_points.get)
            constructor_wins[constructor_winner] += 1

    return championship_wins, constructor_wins, drivers, driver_teams


def plot_and_display_results(championship_wins, constructor_wins, drivers, driver_teams, num_simulations=10000):
    """Plot and display the simulation results"""

    # Calculate probabilities
    win_probs = {driver: championship_wins[driver] / num_simulations for driver in drivers}
    constructor_win_probs = {team: constructor_wins[team] / num_simulations
                             for team in set(driver_teams.values())}

    # Create results directory
    os.makedirs("results", exist_ok=True)

    # Plot results
    plt.figure(figsize=(16, 6))

    # Driver probabilities
    plt.subplot(1, 2, 1)
    sorted_drivers = sorted(win_probs.items(), key=lambda x: x[1], reverse=True)[:10]
    drivers_names = [d[0] for d in sorted_drivers]
    drivers_probs = [d[1] for d in sorted_drivers]

    plt.bar(range(len(drivers_names)), drivers_probs, color='skyblue')
    plt.title("F1 Driver Championship Probabilities")
    plt.ylabel("Probability")
    plt.xlabel("Driver")
    plt.ylim(0, max(drivers_probs) * 1.1 if drivers_probs else 1)
    plt.xticks(range(len(drivers_names)), drivers_names, rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Constructor probabilities
    plt.subplot(1, 2, 2)
    sorted_constructors = sorted(constructor_win_probs.items(), key=lambda x: x[1], reverse=True)
    constructor_names = [c[0] for c in sorted_constructors]
    constructor_probs = [c[1] for c in sorted_constructors]

    plt.bar(range(len(constructor_names)), constructor_probs, color='lightgreen')
    plt.title("F1 Constructor Championship Probabilities")
    plt.ylabel("Probability")
    plt.xlabel("Team")
    plt.ylim(0, max(constructor_probs) * 1.1 if constructor_probs else 1)
    plt.xticks(range(len(constructor_names)), constructor_names, rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig("results/championship_probabilities.pdf", bbox_inches='tight')
    plt.show()

    # Print results
    driver_df = pd.DataFrame.from_dict(win_probs, orient='index', columns=['Win Probability (%)'])
    driver_df['Win Probability (%)'] *= 100
    driver_df = driver_df.sort_values('Win Probability (%)', ascending=False)

    constructor_df = pd.DataFrame.from_dict(constructor_win_probs, orient='index',
                                            columns=['Win Probability (%)'])
    constructor_df['Win Probability (%)'] *= 100
    constructor_df = constructor_df.sort_values('Win Probability (%)', ascending=False)

    print("\n" + "=" * 60)
    print("F1 CHAMPIONSHIP SIMULATION RESULTS")
    print("=" * 60)
    print(f"Simulations run: {num_simulations:,}")
    print("\nDriver Championship Probabilities:")
    print(driver_df.head(10))
    print("\nConstructor Championship Probabilities:")
    print(constructor_df.head(10))


def main():
    """Main function to run the complete F1 championship simulation"""

    folder_path = "/Users/amandali/Downloads/f1data"

    print("F1 Championship Monte Carlo Simulation")
    print("=" * 50)

    # Load raw F1 data
    data = load_and_process_f1_data(folder_path)

    if not data:
        print("No data loaded. Please check the folder path.")
        return

    # Calculate driver probabilities from historical data
    driver_metrics = calculate_driver_probabilities(data)

    if not driver_metrics:
        print("Could not calculate driver metrics. Check data format.")
        return

    # Run Monte Carlo simulation
    championship_wins, constructor_wins, drivers, driver_teams = run_monte_carlo_simulation(driver_metrics)

    # Display results
    plot_and_display_results(championship_wins, constructor_wins, drivers, driver_teams)

    print("\n✓ Simulation complete! Results saved to results/championship_probabilities.pdf")


if __name__ == "__main__":
    main()
