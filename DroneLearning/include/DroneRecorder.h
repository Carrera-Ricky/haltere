#pragma once

#include "DroneAction.h"
#include "DroneState.h"

#include <string>
#include <vector>

namespace drone_learning
{
	struct RecordedStep
	{
		DroneAction action;
		DroneObservation observation;
	};

	class DroneRecorder
	{
	public:
		void Record(const DroneAction& action, const DroneObservation& observation);
		bool SaveCsv(const std::string& path) const;
		static bool LoadActionsCsv(
			const std::string& path,
			std::vector<DroneAction>& actions);

		const std::vector<RecordedStep>& GetSteps() const;

	private:
		std::vector<RecordedStep> m_steps;
	};
}
