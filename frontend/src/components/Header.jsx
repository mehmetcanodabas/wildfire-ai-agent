export default function Header() {

    return (

        <header className="app-header">

            <div className="brand">

                <img
                    src="/wildfireAgent.svg"
                    alt="wildfireAgent"
                    className="brand-logo"
                />

                <span className="brand-subtitle">
                    Geospatial AI for Wildfire Assessment
                </span>

            </div>

        </header>
    );
}