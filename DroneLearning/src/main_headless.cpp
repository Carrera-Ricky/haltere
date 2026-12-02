#include "DroneSimulator.h"
#include "DroneRecorder.h"
#include "DroneSensorModel.h"
#include "DroneInputAdapter.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace
{
	bool NearlyEqual(float left, float right, float tolerance = 0.00001f)
	{
		return std::fabs(left - right) <= tolerance;
	}

	bool SameState(
		const drone_learning::DroneState& left,
		const drone_learning::DroneState& right)
	{
		return NearlyEqual(left.position.x, right.position.x) &&
			NearlyEqual(left.position.y, right.position.y) &&
			NearlyEqual(left.position.z, right.position.z) &&
			NearlyEqual(left.velocity.x, right.velocity.x) &&
			NearlyEqual(left.velocity.y, right.velocity.y) &&
			NearlyEqual(left.velocity.z, right.velocity.z) &&
			NearlyEqual(left.orientation.y, right.orientation.y) &&
			NearlyEqual(left.timestamp, right.timestamp);
	}
}

int main()
{
	using drone_learning::DroneAction;
	using drone_learning::DroneInputAdapter;
	using drone_learning::RawControllerInput;
	using drone_learning::DroneSimulator;
	using drone_learning::DroneState;

	DroneState initialState;
	initialState.position.y = 1.0f;
	drone_learning::DroneSensorModel sensorModel;
	DroneInputAdapter inputAdapter;

	const DroneAction neutralAction = inputAdapter.Adapt(RawControllerInput{});
	const DroneAction lowThrottleAction = inputAdapter.Adapt(
		RawControllerInput{ -0.5f, 0.0f, 0.0f, 0.0f });
	const DroneAction rollAction = inputAdapter.Adapt(
		RawControllerInput{ 0.0f, 0.4f, 0.0f, 0.0f });
	const DroneAction pitchAndYawAction = inputAdapter.Adapt(
		RawControllerInput{ 0.0f, 0.0f, -0.3f, 0.2f });
	if (!NearlyEqual(neutralAction.throttle, 0.5f) ||
		!NearlyEqual(lowThrottleAction.throttle, 0.25f) ||
		!NearlyEqual(rollAction.roll, 0.4f) ||
		!NearlyEqual(pitchAndYawAction.pitch, -0.3f) ||
		!NearlyEqual(pitchAndYawAction.yaw, 0.2f))
	{
		std::cerr << "Input adapter mapping verification failed.\n";
		return EXIT_FAILURE;
	}

	const DroneAction clampedAction = inputAdapter.Adapt(
		RawControllerInput{ 2.0f, -2.0f, 2.0f, -2.0f });
	if (!NearlyEqual(clampedAction.throttle, 1.0f) ||
		!NearlyEqual(clampedAction.roll, -1.0f) ||
		!NearlyEqual(clampedAction.pitch, 1.0f) ||
		!NearlyEqual(clampedAction.yaw, -1.0f))
	{
		std::cerr << "Input adapter clamping verification failed.\n";
		return EXIT_FAILURE;
	}

	auto runSingleAction = [&](DroneAction action)
	{
		DroneSimulator simulator;
		simulator.Reset(initialState);
		simulator.Step(action);
		return simulator.GetState();
	};

	const DroneState throttleState = runSingleAction(DroneAction{ 0.75f, 0.0f, 0.0f, 0.0f });
	const DroneState rollState = runSingleAction(DroneAction{ 0.5f, 1.0f, 0.0f, 0.0f });
	const DroneState pitchState = runSingleAction(DroneAction{ 0.5f, 0.0f, 1.0f, 0.0f });
	const DroneState yawState = runSingleAction(DroneAction{ 0.5f, 0.0f, 0.0f, 1.0f });
	if (throttleState.position.y <= initialState.position.y ||
		rollState.position.x <= initialState.position.x ||
		pitchState.position.z <= initialState.position.z ||
		yawState.orientation.y <= initialState.orientation.y)
	{
		std::cerr << "Control-axis verification failed.\n";
		return EXIT_FAILURE;
	}

	const DroneState clampedState = runSingleAction(DroneAction{ 2.0f, -2.0f, 2.0f, -2.0f });
	const DroneState expectedClampedState = runSingleAction(DroneAction{ 1.0f, -1.0f, 1.0f, -1.0f });
	if (!SameState(clampedState, expectedClampedState))
	{
		std::cerr << "Action clamping verification failed.\n";
		return EXIT_FAILURE;
	}

	std::vector<DroneAction> actions;
	actions.push_back(neutralAction);
	actions.push_back(inputAdapter.Adapt(
		RawControllerInput{ 0.3f, 0.0f, 0.0f, 0.0f }));
	actions.push_back(rollAction);
	actions.push_back(pitchAndYawAction);

	DroneSimulator original;
	drone_learning::DroneRecorder recorder;
	original.Reset(initialState);
	for (const DroneAction& action : actions)
	{
		const DroneState& state = original.Step(action);
		recorder.Record(action, sensorModel.Observe(state));
	}
	if (!recorder.SaveCsv("DroneLearning/rollout.csv"))
	{
		std::cerr << "Could not save rollout.\n";
		return EXIT_FAILURE;
	}

	const DroneState expectedState = original.GetState();

	std::vector<DroneAction> recordedActions;
	if (!drone_learning::DroneRecorder::LoadActionsCsv(
		"DroneLearning/rollout.csv", recordedActions))
	{
		std::cerr << "Could not load rollout.\n";
		return EXIT_FAILURE;
	}
	if (recordedActions.size() != actions.size())
	{
		std::cerr << "Recorded action count mismatch.\n";
		return EXIT_FAILURE;
	}
	float previousTimestamp = -1.0f;
	for (const drone_learning::RecordedStep& step : recorder.GetSteps())
	{
		if (step.observation.timestamp <= previousTimestamp)
		{
			std::cerr << "Timestamp verification failed.\n";
			return EXIT_FAILURE;
		}
		previousTimestamp = step.observation.timestamp;
	}

	DroneSimulator replay;
	replay.Reset(initialState);
	for (const DroneAction& action : recordedActions)
	{
		replay.Step(action);
	}

	if (!SameState(expectedState, replay.GetState()))
	{
		std::cerr << "Replay verification failed.\n";
		return EXIT_FAILURE;
	}

	std::cout << "Replay verification passed.\n"
		<< "Final position: ("
		<< replay.GetState().position.x << ", "
		<< replay.GetState().position.y << ", "
		<< replay.GetState().position.z << ")\n"
		<< "Final yaw: " << replay.GetState().orientation.y << "\n";

	return EXIT_SUCCESS;
}
