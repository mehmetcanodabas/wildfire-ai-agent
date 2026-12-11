import { Flame, ChevronRight } from "lucide-react";


export default function Sidebar({
    wildfires = [],
    selectedWildfireId,
    onSelectWildfire,
    isLoading = false,
    disabled = false
}) {

    return (

        <aside className="sidebar">

            <div className="sidebar-header">

                <h2>Wildfire Regions</h2>

                <p>Select a region to begin.</p>

            </div>

            <div className="wildfire-list">

                {isLoading && (

                    <p className="sidebar-status">
                        Loading wildfire regions...
                    </p>

                )}

                {!isLoading && wildfires.length === 0 && (

                    <p className="sidebar-status">
                        No wildfire regions available.
                    </p>

                )}

                {wildfires.map((wildfire) => {

                    const isSelected = (
                        selectedWildfireId === wildfire.demo_id
                    );

                    return (

                        <button
                            key={wildfire.demo_id}
                            type="button"
                            className={
                                `wildfire-button ${isSelected ? "active" : ""}`
                            }
                            onClick={() => onSelectWildfire(
                                wildfire.demo_id
                            )}
                            aria-pressed={isSelected}
                            disabled={disabled}
                        >

                            <Flame
                                size={18}
                                className="wildfire-icon"
                            />

                            <span>
                                {wildfire.display_name}
                            </span>

                            <ChevronRight
                                size={16}
                                className="wildfire-arrow"
                            />

                        </button>

                    );

                })}

            </div>

        </aside>

    );
}