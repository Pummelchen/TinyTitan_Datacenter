import Foundation

func mistral5NanoParamsFixtureData() throws -> Data {
    guard let url = Bundle.module.url(
        forResource: "Mistral5NanoParams", withExtension: "json",
        subdirectory: "Fixtures")
    else {
        throw NSError(
            domain: "Mistral5NanoTestSupport", code: 1,
            userInfo: [NSLocalizedDescriptionKey: "missing Mistral5NanoParams.json fixture"])
    }
    return try Data(contentsOf: url)
}
