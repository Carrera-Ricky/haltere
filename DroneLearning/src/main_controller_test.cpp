#include "DroneInputAdapter.h"
#include "XInputController.h"

#include <conio.h>
#include <windows.h>

#include <cstdlib>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

int main()
{
	using drone_learning::ControllerSample;
	using drone_learning::DroneAction;
	using drone_learning::DroneInputAdapter;
	using drone_learning::XInputController;

	XInputController controller;
	DroneInputAdapter inputAdapter;
	ControllerSample sample;
	std::uint32_t controllerIndex = 0;
	auto lastDisplay = std::chrono::steady_clock::now() - std::chrono::seconds(1);

	std::cout << "XInput controller test. Press Q to quit.\n";
	std::cout << "Mapping: left Y=throttle, left X=yaw, right X=roll, right Y=pitch.\n"
		<< "Scanning XInput slots 0-3; values refresh every 100 ms.\n";

	while (true)
	{
		if (_kbhit())
		{
			const int key = _getch();
			if (key == 'q' || key == 'Q')
			{
				break;
			}
		}

		const auto now = std::chrono::steady_clock::now();
		if (now - lastDisplay >= std::chrono::milliseconds(100))
		{
			std::ostringstream line;
			line << std::fixed << std::setprecision(2);
			if (controller.PollFirstConnected(controllerIndex, sample))
			{
				const DroneAction action = inputAdapter.Adapt(sample.rawInput);
				line << "slot " << controllerIndex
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
				line << "No XInput controller detected in slots 0-3";
			}
			std::cout << '\r' << std::left << std::setw(120) << line.str()
				<< std::right << std::flush;
			lastDisplay = now;
		}

		Sleep(16);
	}

	std::cout << "\nController test ended.\n";
	return EXIT_SUCCESS;
}
