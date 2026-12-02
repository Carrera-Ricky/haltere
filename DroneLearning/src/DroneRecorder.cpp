#include "DroneRecorder.h"

#include <fstream>
#include <sstream>

namespace drone_learning
{
	void DroneRecorder::Record(
		const DroneAction& action,
		const DroneObservation& observation)
	{
		m_steps.push_back(RecordedStep{ action, observation });
	}

	bool DroneRecorder::SaveCsv(const std::string& path) const
	{
		std::ofstream output(path);
		if (!output)
		{
			return false;
		}

		output << "step,timestamp,throttle,roll,pitch,yaw,"
			"pos_x,pos_y,pos_z,vel_x,vel_y,vel_z,yaw_orientation\n";

		for (size_t index = 0; index < m_steps.size(); ++index)
		{
			const RecordedStep& step = m_steps[index];
			output << index << ','
				<< step.observation.timestamp << ','
				<< step.action.throttle << ','
				<< step.action.roll << ','
				<< step.action.pitch << ','
				<< step.action.yaw << ','
				<< step.observation.position.x << ','
				<< step.observation.position.y << ','
				<< step.observation.position.z << ','
				<< step.observation.velocity.x << ','
				<< step.observation.velocity.y << ','
				<< step.observation.velocity.z << ','
				<< step.observation.orientation.y << '\n';
		}

		return true;
	}

	bool DroneRecorder::LoadActionsCsv(
		const std::string& path,
		std::vector<DroneAction>& actions)
	{
		std::ifstream input(path);
		if (!input)
		{
			return false;
		}

		std::string line;
		if (!std::getline(input, line))
		{
			return false;
		}

		actions.clear();
		while (std::getline(input, line))
		{
			std::stringstream row(line);
			std::string value;
			std::vector<float> columns;

			while (std::getline(row, value, ','))
			{
				columns.push_back(std::stof(value));
			}

			if (columns.size() != 13)
			{
				return false;
			}

			actions.push_back(DroneAction{
				columns[2], columns[3], columns[4], columns[5] });
		}

		return true;
	}

	const std::vector<RecordedStep>& DroneRecorder::GetSteps() const
	{
		return m_steps;
	}
}
