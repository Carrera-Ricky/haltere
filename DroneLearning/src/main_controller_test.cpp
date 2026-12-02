#include "DroneInputAdapter.h"
#include "SDLController.h"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>

int main()
{
	using drone_learning::DroneAction;
	using drone_learning::DroneInputAdapter;
	using drone_learning::SDLController;
	using drone_learning::SDLControllerSample;

	SDLController controller;
	if (!controller.IsReady())
	{
		std::cerr << "SDL initialization failed: " << controller.Error() << '\n';
		return EXIT_FAILURE;
	}

	DroneInputAdapter inputAdapter;
	SDLControllerSample sample;
	auto lastDisplay = std::chrono::steady_clock::now() - std::chrono::seconds(1);

	std::cout << "SDL controller test. Stop with Ctrl+C.\n"
		<< "Mapping: left Y=throttle, left X=yaw, right X=roll, right Y=pitch.\n"
		<< "SDL joysticks detected: " << controller.JoystickCount() << "\n";

	while (true)
	{
		const auto now = std::chrono::steady_clock::now();
		if (now - lastDisplay >= std::chrono::milliseconds(100))
		{
			std::ostringstream line;
			line << std::fixed << std::setprecision(2);
			if (controller.PollFirstConnected(sample))
			{
				const DroneAction action = inputAdapter.Adapt(sample.rawInput);
				line << "SDL " << (sample.mapped ? "mapped" : "raw")
					<< " slot " << sample.joystickIndex << " | " << sample.name
					<< " axes " << sample.axisCount
					<< " | raw T " << std::setw(5) << sample.rawInput.throttle
					<< " Y " << std::setw(5) << sample.rawInput.yaw
					<< " R " << std::setw(5) << sample.rawInput.roll
					<< " P " << std::setw(5) << sample.rawInput.pitch
					<< " | action T " << std::setw(5) << action.throttle
					<< " Y " << std::setw(5) << action.yaw
					<< " R " << std::setw(5) << action.roll
					<< " P " << std::setw(5) << action.pitch
					<< " | triggers L " << sample.leftTrigger
					<< " R " << sample.rightTrigger;
			}
			else
			{
				line << "No SDL joystick available; joysticks detected: "
					<< controller.JoystickCount();
			}
			std::cout << '\r' << std::left << std::setw(140) << line.str()
				<< std::right << std::flush;
			lastDisplay = now;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(16));
	}
}
